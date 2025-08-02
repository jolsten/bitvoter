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

    Rows are unpacked into bits and compared down each column. The most common value is kept in each column. Data is packed back into the input dtype.
    """

    data = np.ascontiguousarray(np.atleast_2d(data))
    num_elements, element_size = data.shape

    # print(f"num_elements = {num_elements}, element_size = {element_size}")
    # print_array(data, "data", fmt="08b")

    unpacked = np.unpackbits(data.view("u1")).reshape(
        num_elements, data.dtype.itemsize * element_size * 8
    )
    # print_array(unpacked, "unpacked", fmt="01b")

    sum = np.sum(unpacked, axis=0)
    # print_array(np.atleast_2d(sum), "avg", fmt=".3f")

    voted = np.round(sum / num_elements).astype("u1")
    # print_array(np.atleast_2d(voted), "voted", fmt="01b")

    result = np.packbits(voted).view(data.dtype)
    # print_array(np.atleast_2d(result), "result", fmt="08b")

    return result
