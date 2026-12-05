import tkinter as tk

try:
    from .neural_network import NeuralNetwork
except ImportError:
    from neural_network import NeuralNetwork

Dataset = list[tuple[list[float], list[float]]]


class NodeTooltip:
    def __init__(self, parent: tk.Misc) -> None:
        self._parent = parent
        self._win: tk.Toplevel | None = None
        self._label: tk.Label | None = None

    def _ensure_widgets(self) -> tuple[tk.Toplevel, tk.Label]:
        if self._win is not None and self._win.winfo_exists() and self._label is not None:
            return self._win, self._label

        tip = tk.Toplevel(self._parent)
        tip.wm_overrideredirect(True)
        tip.attributes("-topmost", True)

        label = tk.Label(
            tip,
            text="",
            justify="left",
            font=("Courier", 9),
            background="#0f172a",
            foreground="#f8fafc",
            padx=8,
            pady=6,
            borderwidth=1,
            relief="solid",
        )
        label.pack()

        self._win = tip
        self._label = label
        return tip, label

    def show(self, text: str, x_root: int, y_root: int) -> None:
        if not text:
            return
        tip, label = self._ensure_widgets()
        label.config(text=text)
        tip.wm_geometry(f"+{x_root + 14}+{y_root + 14}")
        tip.deiconify()

    def move(self, x_root: int, y_root: int) -> None:
        if self._win is not None and self._win.winfo_exists():
            self._win.wm_geometry(f"+{x_root + 14}+{y_root + 14}")

    def hide(self) -> None:
        if self._win is not None and self._win.winfo_exists():
            self._win.withdraw()

    def destroy(self) -> None:
        self.hide()
        if self._win is not None and self._win.winfo_exists():
            self._win.destroy()
        self._win = None
        self._label = None


class LossPlotView:
    def __init__(self, canvas: tk.Canvas) -> None:
        self.canvas = canvas

    def render(self, losses: list[float], function_name: str) -> None:
        canvas = self.canvas
        if not canvas.winfo_exists():
            return

        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 110)

        if not losses:
            canvas.create_text(
                width / 2,
                height / 2,
                text="No training loss history available.",
                font=("Arial", 9),
                fill="#64748b",
            )
            return

        start_loss = losses[0]
        end_loss = losses[-1]
        epochs_count = len(losses)

        canvas.create_text(
            width / 2,
            11,
            text=(
                f"Loss Over Epochs ({function_name})  |  "
                f"Start: {start_loss:.4f}  ->  Final: {end_loss:.6f}  ({epochs_count} epochs)"
            ),
            font=("Arial", 9, "bold"),
            fill="#0f172a",
        )

        left_pad, right_pad, top_pad, bottom_pad = 58, 20, 24, 22
        plot_w = max(80, width - left_pad - right_pad)
        plot_h = max(40, height - top_pad - bottom_pad)
        x0, y0 = left_pad, top_pad
        x1, y1 = left_pad + plot_w, top_pad + plot_h

        max_loss = max(losses)
        min_loss = min(0.0, min(losses))
        loss_span = max(max_loss - min_loss, 1e-9)

        for frac, val in [(0.0, max_loss), (0.5, min_loss + 0.5 * loss_span), (1.0, min_loss)]:
            gy = y0 + frac * plot_h
            canvas.create_line(x0, gy, x1, gy, fill="#e2e8f0", dash=(2, 2))
            canvas.create_text(x0 - 6, gy, text=f"{val:.3f}", anchor="e", font=("Arial", 7), fill="#475569")

        canvas.create_line(x0, y0, x0, y1, fill="#94a3b8", width=1)
        canvas.create_line(x0, y1, x1, y1, fill="#94a3b8", width=1)

        canvas.create_text(x0, y1 + 11, text="Epoch 1", anchor="w", font=("Arial", 7), fill="#475569")
        canvas.create_text(
            x0 + plot_w / 2,
            y1 + 11,
            text=f"Epoch {max(1, epochs_count // 2)}",
            anchor="center",
            font=("Arial", 7),
            fill="#475569",
        )
        canvas.create_text(x1, y1 + 11, text=f"Epoch {epochs_count}", anchor="e", font=("Arial", 7), fill="#475569")

        max_points = 400
        step = max(1, epochs_count // max_points)
        sampled_indices = list(range(0, epochs_count, step))
        if sampled_indices[-1] != epochs_count - 1:
            sampled_indices.append(epochs_count - 1)

        denom = max(1, epochs_count - 1)
        points: list[float] = []
        for idx in sampled_indices:
            px = x0 + (idx / denom) * plot_w
            norm_y = (losses[idx] - min_loss) / loss_span
            py = y1 - norm_y * plot_h
            points.extend([px, py])

        if len(points) >= 4:
            canvas.create_line(*points, fill="#2563eb", width=2, smooth=False)


class NetworkDiagramView:
    def __init__(self, canvas: tk.Canvas, tooltip: NodeTooltip) -> None:
        self.canvas = canvas
        self._tooltip = tooltip
        self._node_details: dict[str, str] = {}

    @staticmethod
    def _node_fill_color(activation: float) -> str:
        clamped = max(0.0, min(1.0, activation))
        r = int(148 + (34 - 148) * clamped)
        g = int(163 + (197 - 163) * clamped)
        b = int(184 + (94 - 184) * clamped)
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def _edge_color(weight: float, src_activation: float) -> str:
        intensity = max(0.0, min(1.0, src_activation))
        base_r, base_g, base_b = 203, 213, 225
        if weight >= 0:
            target_r, target_g, target_b = 22, 163, 74
        else:
            target_r, target_g, target_b = 220, 38, 38

        r = int(base_r + (target_r - base_r) * intensity)
        g = int(base_g + (target_g - base_g) * intensity)
        b = int(base_b + (target_b - base_b) * intensity)
        return f"#{r:02x}{g:02x}{b:02x}"

    def render(self, nn: NeuralNetwork, dataset: Dataset, sample_idx: int) -> None:
        canvas = self.canvas
        if not canvas.winfo_exists() or not dataset:
            return

        self._tooltip.hide()
        self._node_details.clear()
        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 200)

        safe_idx = max(0, min(sample_idx, len(dataset) - 1))
        chosen_inputs, chosen_target = dataset[safe_idx]
        outputs = nn.predict(chosen_inputs)
        chosen_fmt = ", ".join(str(int(v)) for v in chosen_inputs)

        canvas.create_text(
            width / 2,
            11,
            text=f"Selected Input: [{chosen_fmt}]  |  Target: {int(chosen_target[0])}  |  Pred: {outputs[0]:.3f}",
            font=("Arial", 9, "bold"),
            fill="#0f172a",
        )

        columns: list[tuple[str, list[float]]] = [("Input", list(chosen_inputs))]
        for layer_idx, layer in enumerate(nn.layers, start=1):
            label = "Output" if layer_idx == len(nn.layers) else f"Layer {layer_idx}"
            columns.append((label, [neuron.last_output for neuron in layer.neurons]))

        num_cols = len(columns)
        left_margin, right_margin, top_margin, bottom_margin = 70, 70, 42, 20
        usable_w = max(120, width - left_margin - right_margin)
        usable_h = max(70, height - top_margin - bottom_margin)
        col_x = [left_margin + (usable_w * i / max(1, num_cols - 1)) for i in range(num_cols)]

        node_coords: list[list[tuple[float, float]]] = []
        for col_idx, (col_title, values) in enumerate(columns):
            count = len(values)
            x = col_x[col_idx]
            canvas.create_text(x, 25, text=f"{col_title} ({count})", font=("Arial", 9, "bold"), fill="#334155")

            coords: list[tuple[float, float]] = []
            for row_idx in range(count):
                y = top_margin + usable_h / 2 if count == 1 else top_margin + (usable_h * row_idx / (count - 1))
                coords.append((x, y))
            node_coords.append(coords)

        max_abs_weight = 1.0
        for layer in nn.layers:
            for neuron in layer.neurons:
                for w in neuron.weights:
                    max_abs_weight = max(max_abs_weight, abs(w))

        num_layers = len(nn.layers)
        for layer_idx, layer in enumerate(nn.layers):
            src_coords = node_coords[layer_idx]
            dst_coords = node_coords[layer_idx + 1]
            src_activations = columns[layer_idx][1]
            is_output_layer = layer_idx == num_layers - 1

            layer_edges: list[tuple[float, float, float, float, float, float, float, int]] = []
            for dst_idx, neuron in enumerate(layer.neurons):
                x2, y2 = dst_coords[dst_idx]
                for src_idx, weight in enumerate(neuron.weights):
                    x1, y1 = src_coords[src_idx]
                    src_act = src_activations[src_idx]
                    signal = (abs(weight) / max_abs_weight) * src_act
                    layer_edges.append((signal, src_act, x1, y1, x2, y2, weight, len(neuron.weights)))

            layer_edges.sort(key=lambda item: item[0])

            for edge_idx, (_signal, src_act, x1, y1, x2, y2, weight, fan_in) in enumerate(layer_edges):
                weight_norm = abs(weight) / max_abs_weight
                line_width = 0.8 + weight_norm * (0.5 + 3.5 * src_act)
                color = self._edge_color(weight, src_act)
                dash = (3, 3) if src_act < 0.2 else ()

                canvas.create_line(x1, y1, x2, y2, width=line_width, fill=color, dash=dash)

                show_label = is_output_layer or (src_act >= 0.5 and abs(weight) >= 1.5 and fan_in <= 4)
                if show_label:
                    if is_output_layer:
                        stagger = ((edge_idx % 3) - 1) * 9 - 5
                        mx = x1 + (x2 - x1) * 0.5
                        my = y1 + (y2 - y1) * 0.5 + stagger
                        label_text = f"w={weight:+.2f}"
                    else:
                        mx = x1 + (x2 - x1) * 0.5
                        my = y1 + (y2 - y1) * 0.5 - 7
                        label_text = f"{weight:+.1f}"

                    canvas.create_text(mx, my, text=label_text, font=("Arial", 7, "bold"), fill=color)

        radius = 14
        for col_idx, (col_title, values) in enumerate(columns):
            for row_idx, val in enumerate(values):
                x, y = node_coords[col_idx][row_idx]
                fill = self._node_fill_color(val)
                outline_w = 2.5 if val >= 0.7 else 1.5
                node_tag = f"node_{col_idx}_{row_idx}"

                if col_idx == 0:
                    detail_text = f"Input {row_idx + 1}\nActivation: {val:.4f}"
                else:
                    neuron = nn.layers[col_idx - 1].neurons[row_idx]
                    weights_str = ", ".join(f"{w:+.4f}" for w in neuron.weights)
                    detail_text = (
                        f"{col_title} - N{row_idx + 1}\n"
                        f"Activation: {neuron.last_output:.4f}\n"
                        f"Bias:       {neuron.bias:+.4f}\n"
                        f"Weights:    [{weights_str}]"
                    )
                self._node_details[node_tag] = detail_text

                canvas.create_oval(
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                    fill=fill,
                    outline="#0f172a",
                    width=outline_w,
                    tags=(node_tag,),
                )
                canvas.create_text(
                    x,
                    y,
                    text=f"{val:.2f}",
                    font=("Arial", 7, "bold"),
                    fill="#0f172a",
                    tags=(node_tag,),
                )

                canvas.tag_bind(
                    node_tag,
                    "<Enter>",
                    lambda event, tag=node_tag: self._tooltip.show(
                        self._node_details.get(tag, ""), event.x_root, event.y_root
                    ),
                )
                canvas.tag_bind(
                    node_tag,
                    "<Motion>",
                    lambda event: self._tooltip.move(event.x_root, event.y_root),
                )
                canvas.tag_bind(
                    node_tag,
                    "<Leave>",
                    lambda _event: self._tooltip.hide(),
                )