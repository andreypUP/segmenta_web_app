"""SEM PSD Studio — the x50 pore studio and the x2000 particle PSD app as two tabs
of one Gradio app (one process, one port).

Run:  software/pore/.venv/bin/python software/studio.py [--port 7861] [--dev]
"""
import os
import sys
import argparse
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))      # .../software
sys.path.insert(0, os.path.dirname(HERE))              # repo root → `software.particle` resolves
sys.path.insert(0, os.path.join(HERE, "pore"))         # → pore's flat imports + `core`
sys.path.insert(0, HERE)                               # → bare `studio_kit` shared package

import gradio as gr
import app as pore_app                                  # flat module "app" (pore)
from studio_kit.theme import CALIB_CSS                   # shared theme
from software.particle import app as particle_app       # namespaced; no name collision
from software.guide import GUIDE_MD                     # detailed ⓘ guide (annotated screenshots)


# First-visit routing is done CLIENT-SIDE (localStorage + a simulated tab click), NOT with a
# gr.update(selected=...) from studio.load: programmatically selecting the Pores tab (which holds
# a Dataframe) triggers a Gradio dataframe render recursion that hangs the page. A real/simulated
# tab CLICK does not recurse. So the ⓘ Guide tab is the default (no Dataframe → safe), and on a
# returning visit we click the Pores tab. First visit stays on the Guide and records the flag.
#
# The click MUST be deferred until the app has finished mounting/hydrating. studio.load fires
# during Gradio's initial render, and clicking the Pores tab then races that render — the tab
# selects but its panel never mounts (blank Pores), and the Tabs state is left corrupted so later
# clicks can't recover it either. Waiting for `load` + two animation frames lets the tab's real
# click handler attach first, so the programmatic click behaves exactly like a user click (which
# renders fine). poreReady() then verifies the panel actually mounted and retries a few times if
# the tab button wasn't ready yet on the first attempt.
FIRST_RUN_JS = """
() => {
  try {
    const seen = localStorage.getItem('segmenta_seen_guide');
    localStorage.setItem('segmenta_seen_guide', '1');
    if (!seen) return;                                   // first ever visit → stay on the Guide
    const poreTab = () => Array.from(document.querySelectorAll('button[role="tab"]'))
      .find(b => b.textContent.trim() === 'Pores');
    const poreReady = () => document.querySelectorAll('.block').length > 5;  // Pores mounted many blocks
    let tries = 0;
    const clickPores = () => {
      const tab = poreTab();
      if (tab) tab.click();
      if (!poreReady() && ++tries < 10) setTimeout(clickPores, 200);   // not mounted yet → retry
    };
    const go = () => requestAnimationFrame(() => requestAnimationFrame(
      () => setTimeout(clickPores, 150)));               // defer past the initial render/hydration
    if (document.readyState === 'complete') go();
    else window.addEventListener('load', go, { once: true });
  } catch (e) {}
}
"""


def build():
    with gr.Blocks(title="Segmenta") as studio:        # browser tab title
        # Default to the ⓘ Guide tab (first tab, no Dataframe → safe initial render). Returning
        # visits are sent to Pores by FIRST_RUN_JS via a simulated tab click (see note above).
        with gr.Tabs() as tabs:
            with gr.Tab("ⓘ", id="guide"):
                gr.Markdown(GUIDE_MD)
            with gr.Tab("Pores", id="pores"):
                pore_app.build_into(studio)
            with gr.Tab("Particles", id="particles"):
                # SAM2 runs only on the tab's Compute button (the original image is
                # pre-loaded), so opening this tab is instant — no lazy wiring needed.
                particle_app.build_into(studio)
        # First-ever visit stays on the ⓘ Guide and records a localStorage flag; returning visits
        # jump to Pores. Pure client-side — no server round-trip, no tab-switch update.
        studio.load(None, None, None, js=FIRST_RUN_JS)
    # Serialize ALL work to one job at a time across both tabs: while the Particle tab's
    # SAM2 runs, nothing on the Pore tab processes (and vice versa) — they can never pile
    # onto the GPU/CPU at once. Everything but SAM2 is fast, so single-lane is fine here.
    studio.queue(default_concurrency_limit=1)
    return studio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--dev", action="store_true", help="pore dev stage toggles")
    args = ap.parse_args()
    pore_app.DEV = pore_app.DEV or args.dev
    build().launch(server_name="127.0.0.1", server_port=args.port, show_error=True,
                   css=CALIB_CSS, allowed_paths=[tempfile.gettempdir()])


if __name__ == "__main__":
    main()
