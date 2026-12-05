import tkinter as tk

from datasets import default_function_registry
from trainer import TrainingSession
from hello_window import HelloWindow


def main() -> None:
    registry = default_function_registry()
    session = TrainingSession(
        registry=registry,
        layer_sizes=[4, 8, 8, 1],
        epochs=30000,
        learning_rate=0.5,
        seed=42,
    )

    app_window = HelloWindow(
        nn=session.nn,
        losses=[],
        dataset=session.dataset,
        on_train=session.train_current,
        on_train_chunk=session.train_chunk,
        total_epochs=session.total_epochs,
        chunk_size=100,
        on_reset=session.reset_current,
        function_names=registry.names,
        on_select_function=session.select_function,
        activation_names=session.activation_names,
        on_select_activation=session.select_activation,
        loss_names=session.loss_names,
        on_select_loss=session.select_loss,
        learning_rate=session.learning_rate,
        on_select_learning_rate=session.set_learning_rate,
        width=1040,
        height=740,
    )
    app_window.show()

    if isinstance(app_window.window, tk.Tk):
        app_window.window.mainloop()


if __name__ == "__main__":
    main()