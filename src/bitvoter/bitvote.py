import numpy as np
import numpy.typing as npt
from rich.console import Console
from rich.table import Table


def print_array(data: npt.NDArray, title: str, fmt: str = "s"):
    max_columns = 20
    table = Table(title=title)
    for idx in range(min(data.shape[1], max_columns)):
        table.add_column(f"{idx}")

    for idx in range(data.shape[0]):
        table.add_row(*[f"{x:{fmt}}" for x in data[idx, 0:max_columns]])

    console = Console(width=300)
    console.print(table)


def bitvote(data: npt.NDArray) -> npt.NDArray:
    """Bit vote a 2-d array.

    Bit voting is done across multiple rows (i.e. down each column).

    If there are less than 3 rows, the first row is returned as the answer.

    Rows are unpacked into bits and compared down each column. The most common value in each bit column is kept. Data is packed back into the input dtype.
    """
    data = np.ascontiguousarray(np.atleast_2d(data))
    num_elements, element_size = data.shape
    bits = data.dtype.itemsize * element_size * 8

    if num_elements <= 2:
        return data[0]

    unpacked = np.unpackbits(data.view("u1")).reshape(num_elements, bits)
    sum = np.sum(unpacked, axis=0)
    voted = np.round(sum / num_elements).astype("u1")
    result = np.packbits(voted).view(data.dtype)
    return result
