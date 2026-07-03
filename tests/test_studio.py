from software import studio


def test_first_run_js_records_flag_and_clicks_pores_for_returning_visits():
    # First-visit routing is client-side: it must persist a localStorage flag and, for returning
    # visits, click the Pores tab (NOT a gr.update(selected) — that recurses the Dataframe).
    js = studio.FIRST_RUN_JS
    assert "segmenta_seen_guide" in js
    assert "localStorage.setItem" in js
    assert "'Pores'" in js and ".click()" in js


def test_first_run_js_defers_the_click_past_initial_render():
    # The Pores click must NOT fire synchronously inside studio.load: clicking during Gradio's
    # initial render leaves the Pores panel unmounted (blank tab). It must wait for the app to
    # finish loading/hydrating first (load event / animation frames / timeout).
    js = studio.FIRST_RUN_JS
    assert "requestAnimationFrame" in js or "setTimeout" in js
    assert "readyState" in js or "addEventListener('load'" in js


def test_guide_md_mentions_core_steps():
    assert "Upload" in studio.GUIDE_MD and "Segment & Measure" in studio.GUIDE_MD


def test_studio_builds():
    demo = studio.build()
    assert demo is not None
