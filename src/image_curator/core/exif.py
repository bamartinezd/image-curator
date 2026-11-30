"""EXIF / IPTC / XMP extraction via Pillow.

Returns a normalized dict with the fields the schema expects:
    camera_make, camera_model, lens, iso, aperture, shutter_speed,
    focal_length, date_taken (ISO 8601), gps_lat, gps_lon

Unknown / missing fields are returned as None. The function never raises on
malformed EXIF — it returns a dict with whatever it could read.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


# Minimal EXIF tag IDs we care about. Mapped at runtime from PIL.ExifTags.
_TAG_NAMES = {
    "Make",
    "Model",
    "LensModel",
    "ISOSpeedRatings",
    "PhotographicSensitivity",  # newer alias for ISOSpeedRatings
    "FNumber",
    "ExposureTime",
    "FocalLength",
    "DateTimeOriginal",
    "DateTime",
    "GPSInfo",
}


def extract(image_or_path) -> dict:
    """Return a normalized EXIF dict. Never raises on malformed metadata."""
    from PIL import ExifTags, Image

    if hasattr(image_or_path, "_getexif") or hasattr(image_or_path, "getexif"):
        img = image_or_path
        close_after = False
    else:
        img = Image.open(Path(image_or_path))
        close_after = True

    out: dict = {
        "camera_make": None,
        "camera_model": None,
        "lens": None,
        "iso": None,
        "aperture": None,
        "shutter_speed": None,
        "focal_length": None,
        "date_taken": None,
        "gps_lat": None,
        "gps_lon": None,
    }

    try:
        exif = img.getexif()
        if not exif:
            return out

        # Build name → value map for tags we care about.
        name_to_value = {}
        for tag_id, value in exif.items():
            name = ExifTags.TAGS.get(tag_id)
            if name in _TAG_NAMES:
                name_to_value[name] = value

        out["camera_make"] = _str_or_none(name_to_value.get("Make"))
        out["camera_model"] = _str_or_none(name_to_value.get("Model"))
        out["lens"] = _str_or_none(name_to_value.get("LensModel"))

        iso = name_to_value.get("ISOSpeedRatings") or name_to_value.get("PhotographicSensitivity")
        out["iso"] = _to_int(iso)

        out["aperture"] = _to_float(name_to_value.get("FNumber"))
        out["shutter_speed"] = _to_float(name_to_value.get("ExposureTime"))
        out["focal_length"] = _to_float(name_to_value.get("FocalLength"))

        dt_raw = name_to_value.get("DateTimeOriginal") or name_to_value.get("DateTime")
        out["date_taken"] = _parse_exif_datetime(dt_raw)

        gps = name_to_value.get("GPSInfo")
        if gps:
            try:
                # PIL exposes GPSInfo as an IFD; on modern Pillow we can call
                # exif.get_ifd(ExifTags.IFD.GPSInfo) for a clean dict.
                gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(exif, "get_ifd") else None
                if gps_ifd:
                    lat, lon = _parse_gps(gps_ifd)
                    out["gps_lat"] = lat
                    out["gps_lon"] = lon
            except Exception:
                pass
    except Exception:
        # Never let a malformed EXIF block kill indexing.
        return out
    finally:
        if close_after:
            try:
                img.close()
            except Exception:
                pass

    return out


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _str_or_none(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().rstrip("\x00")
    return s if s else None


def _to_int(v) -> int | None:
    if v is None:
        return None
    try:
        # Some cameras encode ISO as a tuple/list (multi-spot metering).
        if isinstance(v, (tuple, list)):
            return int(v[0])
        return int(v)
    except (TypeError, ValueError):
        return None


def _to_float(v) -> float | None:
    if v is None:
        return None
    try:
        # Pillow returns rationals as IFDRational which casts cleanly to float.
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_exif_datetime(raw) -> str | None:
    """EXIF datetimes are usually 'YYYY:MM:DD HH:MM:SS'. Convert to ISO 8601."""
    if not raw:
        return None
    s = str(raw).strip().rstrip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).isoformat()
        except ValueError:
            continue
    return None


def _parse_gps(gps_ifd: dict) -> tuple[float | None, float | None]:
    """GPSLatitude/GPSLongitude come as ((deg,1), (min,1), (sec,N)) tuples + ref."""
    try:
        lat = _gps_to_decimal(gps_ifd.get(2), gps_ifd.get(1))   # GPSLatitude, GPSLatitudeRef
        lon = _gps_to_decimal(gps_ifd.get(4), gps_ifd.get(3))   # GPSLongitude, GPSLongitudeRef
        return lat, lon
    except Exception:
        return None, None


def _gps_to_decimal(coord, ref) -> float | None:
    if not coord or not ref:
        return None
    try:
        d, m, s = (float(x) for x in coord)
        decimal = d + m / 60 + s / 3600
        if str(ref).upper() in ("S", "W"):
            decimal = -decimal
        return decimal
    except (TypeError, ValueError, ZeroDivisionError):
        return None


# --------------------------------------------------------------------------- #
# Orientation handling                                                        #
# --------------------------------------------------------------------------- #

# EXIF Orientation tag values (1..8). Values 5..8 swap width/height because
# the stored pixel data is rotated 90 or 270 degrees relative to display.
_ROTATED_ORIENTATIONS = {5, 6, 7, 8}


def displayable_dimensions(image_or_path) -> tuple[int, int]:
    """Return (width, height) as the photo *displays*, applying EXIF Orientation.

    DSLRs and many phones store portrait shots as landscape pixel data plus an
    EXIF Orientation tag = 6 (rotate 90 CW for display). Without this fix, those
    photos get bucketed as landscape during filtering when they're really portrait.

    Falls back to img.size if the orientation tag is missing or malformed.
    """
    from PIL import ExifTags, Image

    if hasattr(image_or_path, "size") and hasattr(image_or_path, "mode"):
        img = image_or_path
        close_after = False
    else:
        img = Image.open(Path(image_or_path))
        close_after = True

    try:
        w, h = img.size
        try:
            exif = img.getexif() if hasattr(img, "getexif") else None
            if exif:
                # Find the Orientation tag id (it's 274 in the standard).
                orientation = None
                for tag_id, value in exif.items():
                    if ExifTags.TAGS.get(tag_id) == "Orientation":
                        orientation = value
                        break
                if orientation in _ROTATED_ORIENTATIONS:
                    w, h = h, w
        except Exception:
            pass
        return w, h
    finally:
        if close_after:
            try:
                img.close()
            except Exception:
                pass
