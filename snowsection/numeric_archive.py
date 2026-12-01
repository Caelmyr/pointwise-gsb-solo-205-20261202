"""Guard declared numeric member geometry before loading archived observations."""

from io import BytesIO
import math
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.lib import format as np_format

from .values import InputError
from .frame import MAX_UPLOAD


ALLOWED_KINDS = {"b", "i", "u", "f"}
ALLOWED_SIZES = {1, 2, 4, 8}


def inspect_npy(stream, member, pixels, allow_originals=False):
    try:
        version = np_format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np_format.read_array_header_1_0(stream, max_header_size=4096)
        elif version == (2, 0):
            shape, _, dtype = np_format.read_array_header_2_0(stream, max_header_size=4096)
        else:
            raise InputError("The numeric evidence uses an unsupported array format.")
        if dtype.kind not in ALLOWED_KINDS or dtype.itemsize not in ALLOWED_SIZES:
            raise InputError("The numeric evidence must contain supported scalar pixel values.")
        attachment = allow_originals and member.filename in ("supplied.npy", "supplied_mask.npy")
        if attachment:
            if len(shape) != 1 or dtype != np.uint8 or not 0 < shape[0] <= MAX_UPLOAD:
                raise InputError("The supplied attachment exceeds its supported encoding or size.")
        else:
            if len(shape) not in (2, 3) or any(int(n) < 1 or int(n) > 1024 for n in shape):
                raise InputError("The numeric evidence declares an unsupported image extent.")
            if len(shape) == 3 and shape[-1] != 3:
                raise InputError("Three-dimensional numeric evidence must be a visible RGB image.")
            if math.prod(shape[:2]) > pixels:
                raise InputError("A numeric evidence array exceeds the permitted detector size.")
        predicted = stream.tell() + math.prod(shape) * dtype.itemsize
        if predicted != member.file_size:
            raise InputError("The numeric evidence size differs from the array header.")
    except (ValueError, BadZipFile, EOFError, OSError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("The numeric evidence has an unreadable array header.") from exc


def check_headers(data, pixels=750000, *, allow_originals=False):
    try:
        with ZipFile(BytesIO(data)) as container:
            for member in container.infolist():
                with container.open(member) as stream:
                    inspect_npy(stream, member, pixels, allow_originals)
    except (BadZipFile, OSError) as exc:
        raise InputError("The numeric archive is unreadable.") from exc
