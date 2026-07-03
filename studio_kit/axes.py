"""Shared histogram-axis helpers for the pore + particle tabs."""
import gradio as gr


def axis_box_updates(vals, unit):
    """Map the six auto_axis values → gr.update for the six boxes. The three X labels
    carry the current unit (e.g. 'X min (µm)'); the labels update even when a value is blank."""
    x_labels = ("X min", "X max", "X interval")
    out = []
    for i, v in enumerate(vals):
        if i < 3:
            lbl = f"{x_labels[i]} ({unit})"
            out.append(gr.update(label=lbl) if v is None else gr.update(value=v, label=lbl))
        else:
            out.append(gr.update() if v is None else gr.update(value=v))
    return tuple(out)
