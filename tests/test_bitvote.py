import numpy as np
import pytest

from bitvoter import bitvote


@pytest.mark.parametrize(
    "out, in_",
    [
        (0b0000, [0b0000, 0b0001, 0b0010, 0b0100, 0b1000]),
        (0b0000, [0b0000, 0b0011, 0b0110, 0b1100, 0b1001]),
        (0b0000_0000, [0b0000_1010, 0b0000_0101, 0b1010_000, 0b0101_0000]),
        (0x00, [0x00, 0xAA, 0x55]),
        (0xFF, [0xAA, 0x55, 0xFF]),
        (0xAAAA, [0x0000, 0x5555, 0xAAAA, 0xAAAA, 0xAAAA]),
        (0xAAAAAAAA, [0x00000000, 0x55555555, 0xAAAAAAAA, 0xAAAAAAAA, 0xAAAAAAAA]),
    ],
)
@pytest.mark.parametrize("dtype", ["u1", ">u2", ">u4", ">u8", "<u2", "<u4", "<u8"])
def test_bitvote(out, in_, dtype):
    NUM_ELEMENTS = 6

    try:
        arr = np.array([in_] * NUM_ELEMENTS, dtype=dtype).T
    except OverflowError:
        return
    result = bitvote(arr)
    assert result.tolist() == [out] * NUM_ELEMENTS
