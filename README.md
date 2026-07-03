# SEM PSD — Thesis Source Code

Source code accompanying an undergraduate thesis on automated **size distribution
analysis of scanning electron microscopy (SEM) images**, developed as an alternative
to the manual ImageJ workflow. It covers two measurement goals:

- **Pore size distribution** from x50 SEM micrographs.
- **Particle size distribution** from x2000 SEM micrographs.

## Application

The two tools are served together as one Gradio app (**SEM PSD Studio**):

```
pore/.venv/bin/python studio.py [--port 7861]
```

## Repository layout

| Path            | Description                                                        |
| --------------- | ------------------------------------------------------------------ |
| `studio.py`     | Entry point — the pore and particle apps as two tabs of one app.   |
| `pore/`         | Pore size distribution pipeline and app (see `pore/README.md`).    |
| `particle/`     | Particle size distribution pipeline and app.                       |
| `classical/`    | Classical computer-vision components.                              |
| `deep-learning/`| Deep-learning (segmentation) components.                           |
| `studio_kit/`   | Shared UI theme and helpers.                                       |
| `guide.py`      | In-app illustrated user guide.                                     |
| `docs/`         | Guide assets and annotated screenshots.                            |
| `tests/`        | Test suite.                                                        |

## Dependencies

Python dependencies are listed per component in `pore/requirements.txt` and
`particle/requirements.txt`.
