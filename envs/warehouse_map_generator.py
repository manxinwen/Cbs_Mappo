import warnings
from typing import List


def generate_warehouse_map(
    size: int = 16,
    aisle_width: int = 2,
    shelf_width: int = 2,
    num_aisles: int = 3,
    cross_aisles: int = 2,
    border_width: int = 1,
) -> List[str]:
    n = size
    grid = [["." for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i < border_width or i >= n - border_width:
                grid[i][j] = "#"
            elif j < border_width or j >= n - border_width:
                grid[i][j] = "#"

    inner_start = border_width
    inner_end = n - border_width
    inner_size = inner_end - inner_start
    block_width = shelf_width
    segment_width = block_width + aisle_width

    max_cols = inner_size // segment_width
    actual_aisles = min(num_aisles, max_cols)
    if actual_aisles < num_aisles:
        warnings.warn(
            f"地图太小：inner_size={inner_size}, 请求 {num_aisles} 条纵向巷道, 实际只能放 {actual_aisles} 条"
        )

    total_aisle_width = actual_aisles * segment_width
    offset = (inner_size - total_aisle_width) // 2

    aisle_cols = []
    for k in range(actual_aisles):
        col_start = inner_start + offset + k * segment_width
        for j in range(col_start, min(col_start + aisle_width, inner_end)):
            aisle_cols.append(j)
    aisle_cols = sorted(set(aisle_cols))

    if cross_aisles > 0:
        segment_height = inner_size // (cross_aisles + 1)
        cross_rows = []
        for k in range(1, cross_aisles + 1):
            row_start = inner_start + k * segment_height
            for i in range(row_start, min(row_start + aisle_width, inner_end)):
                cross_rows.append(i)
        cross_rows = sorted(set(cross_rows))
    else:
        cross_rows = []

    for i in range(inner_start, inner_end):
        for j in range(inner_start, inner_end):
            if j in aisle_cols:
                grid[i][j] = "."
            elif i in cross_rows:
                grid[i][j] = "."
            else:
                grid[i][j] = "#"

    return ["".join(row) for row in grid]


