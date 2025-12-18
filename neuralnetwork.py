import matplotlib.pyplot as plt

input_neurons = 7
hidden_neurons = 10
output_neurons = 3

x_input = 0
x_hidden = 2
x_output = 4

max_neurons = max(input_neurons, hidden_neurons, output_neurons)

def centered_positions(n):
    start = (max_neurons - n) / 2
    return [start + i for i in range(n)]

input_y = centered_positions(input_neurons)
hidden_y = centered_positions(hidden_neurons)
output_y = centered_positions(output_neurons)

plt.figure(figsize=(8, 5))

# ---- Draw neurons ----
for i, y in enumerate(input_y):
    plt.scatter(x_input, y, s=300)
    plt.text(x_input - 0.3, y, f"x{i+1}", ha="right", va="center")

for i, y in enumerate(hidden_y):
    plt.scatter(x_hidden, y, s=300)
    plt.text(x_hidden, y + 0.25, f"h{i+1}", ha="center")

for i, y in enumerate(output_y):
    plt.scatter(x_output, y, s=300)
    plt.text(x_output + 0.3, y, f"o{i+1}", ha="left", va="center")

# ---- Draw connections ----
for iy in input_y:
    for hy in hidden_y:
        plt.plot([x_input, x_hidden], [iy, hy])

for hy in hidden_y:
    for oy in output_y:
        plt.plot([x_hidden, x_output], [hy, oy])

# ---- Labels ----
plt.text(x_input, max(input_y) + 0.8, "Input Layer", ha="center")
plt.text(x_hidden, max(hidden_y) + 0.8, "Hidden Layer", ha="center")
plt.text(x_output, max(output_y) + 0.8, "Output Layer", ha="center")

plt.axis("off")
plt.title("Centered Neural Network Visualization")
plt.show()
