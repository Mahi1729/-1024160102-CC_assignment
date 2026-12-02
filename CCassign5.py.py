import numpy as np

arr = np.array([10, 20, 30, 40, 50])
add_two = arr + 2
mul_three = arr * 3
div_two = arr / 2

print("Original:", arr)
print("a) + 2:", add_two)
print("b) * 3:", mul_three)
print("c) / 2:", div_two)

arr = np.array([1, 2, 3, 6, 4, 5])
rev_arr = arr[::-1]
print("a) Reversed:", rev_arr)


def most_frequent_and_indices(a):
    vals, counts = np.unique(a, return_counts=True)
    max_count = counts.max()
    top_vals = vals[counts == max_count]

    results = {}
    for val in top_vals:
        indices = np.where(a == val)[0]
        results[int(val)] = indices
    return max_count, results


x = np.array([1, 2, 3, 4, 5, 1, 2, 1, 1, 1])
cnt_x, res_x = most_frequent_and_indices(x)
print(f"b.i) Max frequency = {cnt_x}, details (value -> indices): {res_x}")

y = np.array([1, 1, 1, 2, 3, 4, 2, 4, 3, 3])
cnt_y, res_y = most_frequent_and_indices(y)
print(f"b.ii) Max frequency = {cnt_y}, details (value -> indices): {res_y}")

arr_2d = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("a) 1st row, 2nd col:", arr_2d[0, 1])
print("b) 3rd row, 1st col:", arr_2d[2, 0])

arr_linspace = np.linspace(10, 100, 25)

print("Dimensions (ndim):", arr_linspace.ndim)
print("Shape:", arr_linspace.shape)
print("Total elements (size):", arr_linspace.size)
print("Data type (dtype):", arr_linspace.dtype)
print("Total bytes (nbytes):", arr_linspace.nbytes)

reshaped_t = arr_linspace.reshape(25, 1)
print("Transposed via reshape(25, 1) shape:", reshaped_t.shape)

dot_t = arr_linspace.T
print("Via .T attribute shape:", dot_t.shape)

ucs420_array = np.array([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 15, 20, 35]
])

print("Mean:", np.mean(ucs420_array))
print("Median:", np.median(ucs420_array))
print("Max:", np.max(ucs420_array))
print("Min:", np.min(ucs420_array))
print("Unique elements:", np.unique(ucs420_array))

reshaped_ucs420_array = ucs420_array.reshape(4, 3)
print("Reshaped (4x3):\n", reshaped_ucs420_array)

resized_ucs420_array = np.resize(ucs420_array, (2, 3))
print("Resized (2x3):\n", resized_ucs420_array)
