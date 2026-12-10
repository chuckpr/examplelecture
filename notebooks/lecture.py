import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import textwrap
    import urllib.request

    import marimo as mo
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    return (
        AutoModelForMaskedLM,
        AutoTokenizer,
        RandomForestClassifier,
        mo,
        np,
        pd,
        textwrap,
        torch,
        train_test_split,
        urllib,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Learning what AI learns: Sparse autoencoders for AI interpretability
    """)


@app.cell(hide_code=True)
def _(mo, pd):
    titanic = pd.read_csv(
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    )

    mo.vstack([
        mo.md(r"""
        **Tabular data**
        """),
        titanic,
    ])
    return (titanic,)


@app.cell(hide_code=True)
def _(RandomForestClassifier, mo, titanic, train_test_split):
    X = titanic[["pclass", "sex", "age", "sibsp", "parch", "fare"]]
    X = X.assign(sex=(X["sex"] == "male").astype(int))
    y = titanic["survived"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    model = RandomForestClassifier(random_state=0).fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    mo.show_code(mo.md(f"Test accuracy: **{accuracy:.2f}**"))


@app.cell(hide_code=True)
def _(mo, textwrap, urllib):
    cas9_fasta = (
        urllib.request.urlopen("https://rest.uniprot.org/uniprotkb/Q99ZW2.fasta")
        .read()
        .decode()
    )
    cas9_header, *_seq_lines = cas9_fasta.splitlines()
    cas9 = "".join(_seq_lines)

    mo.md(f"""
    But what about a protein sequence?

    What's `X`?

    ```
    {cas9_header}
    {textwrap.fill(cas9, 80)}
    ```
    """)
    return (cas9,)


@app.cell(hide_code=True)
def _(cas9, mo, np, pd):
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"

    X_onehot = np.array(
        [[aa == a for aa in cas9 for a in amino_acids]], dtype=int
    )

    _cols = [f"{i + 1}{aa}:{a}" for i, aa in enumerate(cas9[:3]) for a in amino_acids]

    mo.show_code(pd.DataFrame(X_onehot[:, :60], index=["Cas9"], columns=_cols))
    return (amino_acids,)


@app.cell(hide_code=True)
def _(mo):
    _aas = ["A", "C", "…", "Y"]
    _positions = ["1", "2", "…", "N"]
    # which amino acid is "hot" at each position (None = hidden behind "…")
    _hot = {
        "seq 1": ["A", "Y", None, "C"],
        "seq 2": ["Y", "A", None, None],
        "⋮": None,
        "seq n": ["C", None, None, "Y"],
    }

    _cell = "padding: 4px 8px; text-align: center; border: 1px solid #ddd;"
    _one = _cell + "background: #4c78a8; color: white; font-weight: bold;"
    _sep = "border-left: 3px solid #333;"

    _head1 = "<th style='" + _cell + "'></th>" + "".join(
        f"<th colspan=4 style='{_cell}{_sep}'>position {p}</th>" for p in _positions
    )
    _head2 = "<th style='" + _cell + "'></th>" + "".join(
        f"<th style='{_cell}{_sep if i == 0 else ''}'>{aa}</th>"
        for _p in _positions
        for i, aa in enumerate(_aas)
    )

    _body = ""
    for _name, _row in _hot.items():
        _tds = ""
        for _j, _p in enumerate(_positions):
            for _i, _aa in enumerate(_aas):
                _s = _sep if _i == 0 else ""
                if _row is None:
                    _tds += f"<td style='{_cell}{_s}'>⋮</td>"
                elif _p == "…" or _aa == "…":
                    _tds += f"<td style='{_cell}{_s}'>…</td>"
                elif _row[_j] == _aa:
                    _tds += f"<td style='{_one}{_s}'>1</td>"
                else:
                    _tds += f"<td style='{_cell}{_s}'>0</td>"
        _body += f"<tr><th style='{_cell}'>{_name}</th>{_tds}</tr>"

    mo.vstack([
        mo.Html(
            f"<table style='border-collapse: collapse; font-family: monospace;'>"
            f"<tr>{_head1}</tr><tr>{_head2}</tr>{_body}</table>"
        ),
        mo.md("`X`: n sequences × (N positions × 20 amino acids)"),
    ])


@app.cell(hide_code=True)
def _(mo, np):
    def encoder_diagram(tokens, masked, mask_label="?", vocab=None, seed=0):
        """Cartoon of an encoder, left to right: tokens in, masked token
        predicted out, and a hidden state intercepted as a grid of numbers
        (one row per token).

        Each token is either text (e.g. an amino acid) or an image URL /
        data URI (e.g. an image patch). If `vocab` is given, the prediction
        for the masked token is drawn as a probability distribution over it.
        """
        blue, orange, grey = "#4c78a8", "#f58518", "#999"
        box, bh, pitch, y0 = 40, 36, 44, 20
        n = len(tokens)
        ys = [y0 + i * pitch for i in range(n)]
        col_h = (n - 1) * pitch + bh
        x_in, x_out = 20, 420
        layer_xs, lw = [100, 180, 260, 340], 44

        def is_image(t):
            return t.startswith(("data:", "http"))

        def token(x, y, t, highlight, faded):
            fill = orange if highlight else "white"
            s = f"<rect x='{x}' y='{y}' width='{box}' height='{bh}' rx='6' fill='{fill}' stroke='{grey}'/>"
            if is_image(t):
                op = 0.35 if faded else 1
                s += f"<image href='{t}' x='{x + 3}' y='{y + 3}' width='{box - 6}' height='{bh - 6}' opacity='{op}'/>"
            else:
                color = "white" if highlight else ("#bbb" if faded else "#333")
                s += f"<text x='{x + box / 2}' y='{y + 24}' text-anchor='middle' font-size='18' fill='{color}'>{t}</text>"
            return s

        svg = ""
        # arrows between columns, one per token row
        stops = [(x_in + box, layer_xs[0])]
        stops += [(a + lw, b) for a, b in zip(layer_xs, layer_xs[1:])]
        stops += [(layer_xs[-1] + lw, x_out)]
        # one arrow per step: the whole sequence moves through together
        mid = y0 + col_h / 2
        for x1, x2 in stops:
            svg += f"<line x1='{x1 + 4}' y1='{mid}' x2='{x2 - 6}' y2='{mid}' stroke='#bbb' stroke-width='3' marker-end='url(#arrow)'/>"
        # input and output sequences, each drawn as one unit
        for x in [x_in, x_out]:
            svg += f"<rect x='{x - 6}' y='{y0 - 6}' width='{box + 12}' height='{col_h + 12}' rx='8' fill='#f4f4f4' stroke='#ddd'/>"

        # encoder layers
        for x in layer_xs:
            cx, cy = x + lw / 2, y0 + col_h / 2
            svg += (
                f"<rect x='{x}' y='{y0 - 10}' width='{lw}' height='{col_h + 20}' rx='6' fill='#e8eef5' stroke='{blue}'/>"
                f"<text x='{cx}' y='{cy + 5}' text-anchor='middle' font-size='15' fill='{blue}' "
                f"transform='rotate(-90 {cx} {cy})'>encoder layer</text>"
            )

        # input (one token masked) and output (the masked token predicted)
        for i, (y, t) in enumerate(zip(ys, tokens)):
            svg += token(x_in, y, mask_label if i == masked else t, i == masked, faded=False)
            svg += token(x_out, y, t, i == masked, faded=True)

        # right column: distribution (top) and intercepted hidden state (bottom)
        px = x_out + box + 50
        pw, ph = 280, 170
        rng = np.random.default_rng(seed)
        c, ncols = 22, 10
        gx, gy = px + 24, y0 + 180
        width = px + pw + 20

        if vocab:
            rng_p = np.random.default_rng(seed + 1)
            p = rng_p.dirichlet(np.full(len(vocab), 0.5))
            if tokens[masked] in vocab:
                p[list(vocab).index(tokens[masked])] += 1.5
            p = p / p.sum()
            bw, bgap, hmax = 10, 3, 100
            py = y0 - 10
            my = ys[masked] + bh / 2
            elbow = x_out + box + 25
            svg += f"<path d='M {x_out + box} {my} H {elbow} V {py + 85} H {px}' stroke='{orange}' stroke-width='2.5' fill='none'/>"
            svg += f"<rect x='{px}' y='{py}' width='{pw}' height='{ph}' rx='6' fill='white' stroke='{grey}'/>"
            base = py + 20 + hmax
            for k, a in enumerate(vocab):
                bx = px + (pw - len(vocab) * (bw + bgap)) / 2 + k * (bw + bgap)
                h = hmax * p[k] / p.max()
                sel = a == tokens[masked]
                svg += (
                    f"<rect x='{bx}' y='{base - h}' width='{bw}' height='{h}' fill='{orange if sel else grey}'/>"
                    f"<text x='{bx + bw / 2}' y='{base + 16}' text-anchor='middle' font-size='11' "
                    f"fill='{orange if sel else '#666'}' font-weight='{'bold' if sel else 'normal'}'>{a}</text>"
                )
            svg += f"<text x='{px + pw / 2}' y='{py + ph - 10}' text-anchor='middle' font-size='12' fill='#666'>P(amino acid)</text>"

        # intercept a hidden state: one row of numbers per token
        tx = layer_xs[-1] + lw / 2
        ty = y0 + col_h + 36
        svg += f"<path d='M {tx} {y0 + col_h + 12} V {ty} H {gx + ncols * c / 2} V {gy + n * c + 6}' stroke='{orange}' stroke-width='2.5' stroke-dasharray='6 4' fill='none' marker-end='url(#arrow_o)'/>"
        for r, t in enumerate(tokens):
            for k in range(ncols):
                svg += f"<rect x='{gx + k * c}' y='{gy + r * c}' width='{c - 2}' height='{c - 2}' fill='{blue}' fill-opacity='{rng.uniform(0.15, 1):.2f}'/>"
            if is_image(t):
                svg += f"<image href='{t}' x='{gx - 24}' y='{gy + r * c}' width='{c - 2}' height='{c - 2}'/>"
            else:
                svg += f"<text x='{gx - 8}' y='{gy + r * c + 15}' text-anchor='end' font-size='13' fill='#666'>{t}</text>"

        height = ty + 14
        return mo.Html(f"""
        <svg viewBox='0 0 {width} {height}' style='font-family: monospace; display: block; margin: auto; width: 100%; max-height: 85vh;'>
          <defs>
            <marker id='arrow' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='4' markerHeight='4' orient='auto'>
              <path d='M0,0 L10,5 L0,10 z' fill='#bbb'/></marker>
            <marker id='arrow_o' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='6' markerHeight='6' orient='auto'>
              <path d='M0,0 L10,5 L0,10 z' fill='{orange}'/></marker>
          </defs>
          {svg}
        </svg>
        """)

    return (encoder_diagram,)


@app.cell(hide_code=True)
def _(amino_acids, cas9, encoder_diagram):
    encoder_diagram(list(cas9[:8]), masked=5, vocab=amino_acids)


@app.cell(hide_code=True)
def _(AutoModelForMaskedLM, AutoTokenizer, mo):
    esm_checkpoint = "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(esm_checkpoint)
    esm_model = AutoModelForMaskedLM.from_pretrained(esm_checkpoint).eval()

    mo.show_code(esm_model)
    return esm_model, tokenizer


@app.cell(hide_code=True)
def _(cas9, esm_model, mo, tokenizer, torch):
    inputs = tokenizer(cas9, return_tensors="pt")

    with torch.no_grad():
        outputs = esm_model(**inputs, output_hidden_states=True)

    emb = outputs.hidden_states[-1]
    emb.shape  # (1, 1370, 320) = 320 numbers per position

    # One vector per sequence: pool over positions (drop start/end tokens)
    # emb[:, 1:-1].mean(dim=1).shape  # (1, 320)
    # emb[:, 1:-1].max(dim=1).values.shape  # (1, 320)

    mo.show_code(emb.shape)


@app.cell(hide_code=True)
def _(mo, np):
    _seqs = ["MDKKYSIGLD…", "MKRNYILGLD…", "⋮", "MNQKFILGLD…"]
    _dims = ["1", "2", "…", "320"]
    _y = [0.82, 0.15, None, 0.47]
    _vals = np.random.default_rng(1).normal(0, 0.6, (len(_seqs), len(_dims)))

    _cell = "padding: 6px 10px; text-align: center; border: 1px solid #ddd;"
    _ycell = _cell + "border-left: 3px solid #333; background: #fdf0e2;"

    def _shade(v):
        _rgb = "76, 120, 168" if v > 0 else "245, 133, 24"
        return f"background: rgba({_rgb}, {min(abs(v), 1):.2f});"

    _head1 = (
        f"<th style='{_cell}'></th>"
        f"<th colspan={len(_dims)} style='{_cell}'><code>X</code>: ESM2 embedding</th>"
        f"<th style='{_ycell}'><code>y</code></th>"
    )
    _head2 = (
        f"<th style='{_cell}'>sequence</th>"
        + "".join(f"<th style='{_cell}'>{'…' if d == '…' else 'dim ' + d}</th>" for d in _dims)
        + f"<th style='{_ycell}'>activity</th>"
    )

    _body = ""
    for _r, _s in enumerate(_seqs):
        if _s == "⋮":
            _tds = "".join(f"<td style='{_cell}'>⋮</td>" for _ in _dims)
            _body += f"<tr><td style='{_cell}'>⋮</td>{_tds}<td style='{_ycell}'>⋮</td></tr>"
            continue
        _tds = ""
        for _k, _d in enumerate(_dims):
            if _d == "…":
                _tds += f"<td style='{_cell}'>…</td>"
            else:
                _tds += f"<td style='{_cell}{_shade(_vals[_r, _k])}'>{_vals[_r, _k]:+.2f}</td>"
        _body += f"<tr><td style='{_cell}'>{_s}</td>{_tds}<td style='{_ycell}'>{_y[_r]:.2f}</td></tr>"

    mo.vstack([
        mo.Html(
            f"<table style='border-collapse: collapse; font-family: monospace; font-size: 16px; margin: auto;'>"
            f"<tr>{_head1}</tr><tr>{_head2}</tr>{_body}</table>"
        ),
        mo.md("""
    ```python
    model.fit(X, y)
    model.predict(X_new)
    ```
    """),
    ], align="center", gap=2)


@app.cell(hide_code=True)
def _(mo, np):
    _cat = mo.image(
        "https://i0.wp.com/catcaresolutions.com/wp-content/uploads/2019/07/funny-wet-cat.jpg?w=880&ssl=1",
        height=230,
    )

    _text = mo.Html(
        "<div style='width: 400px; min-height: 230px; display: flex; align-items: center; "
        "padding: 0 20px; border-left: 4px solid #4c78a8; font-size: 20px; line-height: 1.5; font-style: italic; color: #333;'>"
        "<div>“Thrice the brinded cat hath mew’d.<br>…<br>Double, double toil and trouble;<br>Fire burn and cauldron bubble.”<div style='font-size: 16px; font-style: normal; color: #666; margin-top: 12px;'>— <i>Macbeth</i>, Act 4, Scene 1</div></div>"
        "</div>"
    )

    def _vector(seed):
        _v = np.random.default_rng(seed).normal(0, 0.6, 8)
        _cells = "".join(
            f"<span style='display: inline-block; width: 26px; height: 26px; margin: 1px; "
            f"background: rgba({'76, 120, 168' if x > 0 else '245, 133, 24'}, {min(abs(x), 1):.2f});'></span>"
            for x in _v
        )
        return mo.Html(f"<div style='font-family: monospace; font-size: 20px;'>[{_cells} … ]</div>")

    def _column(thing, encoder, seed):
        return mo.vstack(
            [
                thing,
                mo.md(f"↓ <span style='color: #4c78a8;'>{encoder}</span> ↓"),
                _vector(seed),
            ],
            align="center",
            gap=1,
        )

    mo.hstack(
        [_column(_cat, "image encoder", 2), _column(_text, "text encoder", 3)],
        justify="space-around",
        align="start",
    )


@app.cell(hide_code=True)
def _(mo):
    _url = "https://i0.wp.com/catcaresolutions.com/wp-content/uploads/2019/07/funny-wet-cat.jpg?w=880&ssl=1"
    _size = 336  # 14 patches x 24 px
    _grid = (
        "linear-gradient(to right, rgba(255,255,255,0.8) 1px, transparent 1px), "
        "linear-gradient(to bottom, rgba(255,255,255,0.8) 1px, transparent 1px)"
    )
    _patched_cat = mo.Html(f"""
    <div style='position: relative; width: {_size}px; height: {_size}px;'>
      <img src='{_url}' style='width: 100%; height: 100%; object-fit: cover;'/>
      <div style='position: absolute; inset: 0; background-image: {_grid};
                  background-size: {_size / 14}px {_size / 14}px;'></div>
    </div>
    """)

    _row = "padding: 8px 14px; border-bottom: 1px solid #ddd;"
    _stats = mo.Html(f"""
    <table style='border-collapse: collapse; font-family: monospace; font-size: 20px;'>
      <tr><td style='{_row}'>pixels</td><td style='{_row}'>224 × 224 × 3</td><td style='{_row}'>= 150,528</td></tr>
      <tr><td style='{_row}'>patches</td><td style='{_row}'>14 × 14</td><td style='{_row}'>= 196</td></tr>
      <tr><td style='{_row}'>numbers / patch</td><td style='{_row}'></td><td style='{_row} color: #4c78a8; font-weight: bold;'>768</td></tr>
    </table>
    """)

    mo.vstack(
        [
            mo.hstack(
                [_patched_cat, mo.md("## →"), mo.vstack([mo.md("**CLIP ViT-B/16**"), _stats], gap=1)],
                justify="center",
                align="center",
                gap=3,
            ),
            mo.md("## Only 768 ideas to describe images?"),
        ],
        align="center",
        gap=2,
    )


@app.cell(hide_code=True)
def _(mo):
    _feats = ["dim 1", "dim 2", "dim 3", "dim 4"]
    _ideas = ["cat", "wet", "whiskers", "sink", "panic", "fur", "bath"]
    # which features each idea is built from
    _edges = {
        "cat": [0, 1], "wet": [1, 2], "whiskers": [0, 3], "sink": [2, 3],
        "panic": [1, 3], "fur": [0, 2], "bath": [0, 2, 3],
    }
    _hl_feat, _hl_idea = 1, "bath"  # one feature -> many ideas; one idea <- many features

    _blue, _orange, _dark, _grey = "#4c78a8", "#f58518", "#1f3b5c", "#ccc"
    _bw, _bh, _pitch, _top = 110, 34, 46, 60
    _xl, _xr = 60, 420
    _yi = [_top + i * _pitch for i in range(len(_ideas))]
    _off = (len(_ideas) - len(_feats)) * _pitch / 2
    _yf = [_top + _off + i * _pitch for i in range(len(_feats))]

    _lines, _hl_lines = "", ""
    for _idea, _fs in _edges.items():
        _j = _ideas.index(_idea)
        for _f in _fs:
            _x1, _y1, _x2, _y2 = _xl + _bw, _yf[_f] + _bh / 2, _xr, _yi[_j] + _bh / 2
            _d = f"M {_x1} {_y1} C {_x1 + 120} {_y1}, {_x2 - 120} {_y2}, {_x2} {_y2}"
            if _f == _hl_feat:
                _hl_lines += f"<path d='{_d}' stroke='{_orange}' stroke-width='3.5' fill='none'/>"
            elif _idea == _hl_idea:
                _hl_lines += f"<path d='{_d}' stroke='{_dark}' stroke-width='3.5' fill='none'/>"
            else:
                _lines += f"<path d='{_d}' stroke='{_grey}' stroke-width='1.5' fill='none'/>"

    def _node(x, y, label, fill, stroke, color):
        return (
            f"<rect x='{x}' y='{y}' width='{_bw}' height='{_bh}' rx='6' fill='{fill}' stroke='{stroke}' stroke-width='2'/>"
            f"<text x='{x + _bw / 2}' y='{y + 23}' text-anchor='middle' font-size='17' fill='{color}'>{label}</text>"
        )

    _nodes = ""
    for _i, (_y, _f) in enumerate(zip(_yf, _feats)):
        _hl = _i == _hl_feat
        _nodes += _node(_xl, _y, _f, _orange if _hl else "#e8eef5", _orange if _hl else _blue, "white" if _hl else _blue)
    for _y, _idea in zip(_yi, _ideas):
        _hl = _idea == _hl_idea
        _nodes += _node(_xr, _y, _idea, _dark if _hl else "white", _dark if _hl else "#999", "white" if _hl else "#333")

    _bottom = _yi[-1] + _bh
    _labels = (
        f"<text x='{_xl + _bw / 2}' y='{_top - 22}' text-anchor='middle' font-size='16' fill='#666'>768 features</text>"
        f"<text x='{_xr + _bw / 2}' y='{_top - 22}' text-anchor='middle' font-size='16' fill='#666'>ideas</text>"
        f"<text x='{_xl + _bw / 2}' y='{_yf[-1] + _bh + 30}' text-anchor='middle' font-size='20' fill='#999'>⋮</text>"
        f"<text x='{_xr + _bw / 2}' y='{_bottom + 30}' text-anchor='middle' font-size='20' fill='#999'>⋮</text>"
    )

    mo.vstack([
        mo.md("## We want to know what the model *sees*\n\nBut its features are **entangled**: one feature mixes many ideas."),
        mo.Html(f"""
    <svg viewBox='0 0 {_xr + _bw + 60} {_bottom + 50}' style='font-family: monospace; display: block; margin: auto; width: 100%; max-height: 65vh;'>
      {_lines}{_hl_lines}{_nodes}{_labels}
    </svg>
    """),
    ])


@app.cell(hide_code=True)
def _(mo):
    _feats = ["dim 1", "dim 2", "dim 3", "dim 4", "dim 5", "dim 6", "dim 7"]
    _ideas = ["cat", "wet", "whiskers", "sink", "panic", "fur", "bath"]
    # which features each idea is built from
    _edges = {_idea: [_i] for _i, _idea in enumerate(_ideas)}  # one dim per idea
    _hl_feat, _hl_idea = None, None

    _blue, _orange, _dark, _grey = "#4c78a8", "#f58518", "#1f3b5c", "#ccc"
    _bw, _bh, _pitch, _top = 110, 34, 46, 60
    _xl, _xr = 60, 420
    _yi = [_top + i * _pitch for i in range(len(_ideas))]
    _off = (len(_ideas) - len(_feats)) * _pitch / 2
    _yf = [_top + _off + i * _pitch for i in range(len(_feats))]

    _lines, _hl_lines = "", ""
    for _idea, _fs in _edges.items():
        _j = _ideas.index(_idea)
        for _f in _fs:
            _x1, _y1, _x2, _y2 = _xl + _bw, _yf[_f] + _bh / 2, _xr, _yi[_j] + _bh / 2
            _d = f"M {_x1} {_y1} C {_x1 + 120} {_y1}, {_x2 - 120} {_y2}, {_x2} {_y2}"
            if _f == _hl_feat:
                _hl_lines += f"<path d='{_d}' stroke='{_orange}' stroke-width='3.5' fill='none'/>"
            elif _idea == _hl_idea:
                _hl_lines += f"<path d='{_d}' stroke='{_dark}' stroke-width='3.5' fill='none'/>"
            else:
                _lines += f"<path d='{_d}' stroke='{_blue}' stroke-width='2.5' fill='none'/>"

    def _node(x, y, label, fill, stroke, color):
        return (
            f"<rect x='{x}' y='{y}' width='{_bw}' height='{_bh}' rx='6' fill='{fill}' stroke='{stroke}' stroke-width='2'/>"
            f"<text x='{x + _bw / 2}' y='{y + 23}' text-anchor='middle' font-size='17' fill='{color}'>{label}</text>"
        )

    _nodes = ""
    for _i, (_y, _f) in enumerate(zip(_yf, _feats)):
        _hl = _i == _hl_feat
        _nodes += _node(_xl, _y, _f, _orange if _hl else "#e8eef5", _orange if _hl else _blue, "white" if _hl else _blue)
    for _y, _idea in zip(_yi, _ideas):
        _hl = _idea == _hl_idea
        _nodes += _node(_xr, _y, _idea, _dark if _hl else "white", _dark if _hl else "#999", "white" if _hl else "#333")

    _bottom = _yi[-1] + _bh
    _labels = (
        f"<text x='{_xl + _bw / 2}' y='{_top - 22}' text-anchor='middle' font-size='16' fill='#666'>features</text>"
        f"<text x='{_xr + _bw / 2}' y='{_top - 22}' text-anchor='middle' font-size='16' fill='#666'>ideas</text>"
        f"<text x='{_xl + _bw / 2}' y='{_yf[-1] + _bh + 30}' text-anchor='middle' font-size='20' fill='#999'>⋮</text>"
        f"<text x='{_xr + _bw / 2}' y='{_bottom + 30}' text-anchor='middle' font-size='20' fill='#999'>⋮</text>"
    )

    mo.Html(f"""
    <svg viewBox='0 0 {_xr + _bw + 60} {_bottom + 50}' style='font-family: monospace; display: block; margin: auto; width: 100%; max-height: 80vh;'>
      {_lines}{_hl_lines}{_nodes}{_labels}
    </svg>
    """)


@app.cell(hide_code=True)
def _(mo):
    _blue = "#4c78a8"
    _ideas = ["cat", "wet", "whiskers", "sink", "panic", "fur", "bath", "drain", "⋮"]
    _bw, _bh, _pitch, _top = 110, 30, 38, 20
    _xf1, _xf2, _bar = 150, 360, 28
    _h_in = (len(_ideas) - 1) * _pitch + _bh
    _mid = _top + _h_in / 2
    _h_mid = 70

    _svg = (
        f"<polygon points='{_xf1},{_top} {_xf2},{_mid - _h_mid / 2} {_xf2},{_mid + _h_mid / 2} {_xf1},{_top + _h_in}' "
        f"fill='#e8eef5' stroke='{_blue}' stroke-width='2'/>"
        f"<text x='{(_xf1 + _xf2) / 2}' y='{_mid + 6}' text-anchor='middle' font-size='20' fill='{_blue}'>CLIP</text>"
        f"<rect x='{_xf2}' y='{_mid - _h_mid / 2}' width='{_bar}' height='{_h_mid}' rx='4' fill='{_blue}'/>"
        f"<text x='{_xf2 + _bar / 2}' y='{_mid + _h_mid / 2 + 30}' text-anchor='middle' font-size='22' "
        f"font-weight='bold' fill='{_blue}'>768</text>"
    )
    for _i, _idea in enumerate(_ideas):
        _y = _top + _i * _pitch
        if _idea == "⋮":
            _svg += f"<text x='{20 + _bw / 2}' y='{_y + 22}' text-anchor='middle' font-size='22' fill='#999'>⋮</text>"
        else:
            _svg += (
                f"<rect x='20' y='{_y}' width='{_bw}' height='{_bh}' rx='6' fill='white' stroke='#999' stroke-width='2'/>"
                f"<text x='{20 + _bw / 2}' y='{_y + 21}' text-anchor='middle' font-size='16' fill='#333'>{_idea}</text>"
            )

    _left = mo.Html(
        f"<svg viewBox='0 0 {_xf2 + _bar + 20} {_top + _h_in + 50}' "
        f"style='font-family: monospace; width: 420px; max-height: 70vh;'>{_svg}</svg>"
    )
    _right = mo.Html("<div style='font-size: 220px; font-weight: bold; color: #999; line-height: 1;'>?</div>")

    mo.hstack([_left, _right], justify="space-around", align="center", widths="equal")


@app.cell(hide_code=True)
def _(mo):
    _blue = "#4c78a8"
    _ideas = ["cat", "wet", "whiskers", "sink", "panic", "fur", "bath", "drain", "⋮"]
    _bw, _bh, _pitch, _top = 110, 30, 38, 20
    _xf1, _xf2, _bar = 150, 360, 28
    _h_in = (len(_ideas) - 1) * _pitch + _bh
    _mid = _top + _h_in / 2
    _h_mid = 70

    _svg = (
        f"<polygon points='{_xf1},{_top} {_xf2},{_mid - _h_mid / 2} {_xf2},{_mid + _h_mid / 2} {_xf1},{_top + _h_in}' "
        f"fill='#e8eef5' stroke='{_blue}' stroke-width='2'/>"
        f"<text x='{(_xf1 + _xf2) / 2}' y='{_mid + 6}' text-anchor='middle' font-size='20' fill='{_blue}'>CLIP</text>"
        f"<rect x='{_xf2}' y='{_mid - _h_mid / 2}' width='{_bar}' height='{_h_mid}' rx='4' fill='{_blue}'/>"
        f"<text x='{_xf2 + _bar / 2}' y='{_mid + _h_mid / 2 + 30}' text-anchor='middle' font-size='22' "
        f"font-weight='bold' fill='{_blue}'>768</text>"
    )
    for _i, _idea in enumerate(_ideas):
        _y = _top + _i * _pitch
        if _idea == "⋮":
            _svg += f"<text x='{20 + _bw / 2}' y='{_y + 22}' text-anchor='middle' font-size='22' fill='#999'>⋮</text>"
        else:
            _svg += (
                f"<rect x='20' y='{_y}' width='{_bw}' height='{_bh}' rx='6' fill='white' stroke='#999' stroke-width='2'/>"
                f"<text x='{20 + _bw / 2}' y='{_y + 21}' text-anchor='middle' font-size='16' fill='#333'>{_idea}</text>"
            )

    _left = mo.Html(
        f"<svg viewBox='0 0 {_xf2 + _bar + 20} {_top + _h_in + 50}' "
        f"style='font-family: monospace; width: 420px; max-height: 70vh;'>{_svg}</svg>"
    )
    _orange = "#f58518"
    _n_cells, _xs1, _xs2 = 24, 20 + _bar, 20 + _bar + 210
    _cell_h = _h_in / _n_cells
    _rsvg = (
        f"<polygon points='{_xs1},{_mid - _h_mid / 2} {_xs2},{_top} {_xs2},{_top + _h_in} {_xs1},{_mid + _h_mid / 2}' "
        f"fill='#fdf0e2' stroke='{_orange}' stroke-width='2'/>"
        f"<text x='{(_xs1 + _xs2) / 2 + 10}' y='{_mid - 4}' text-anchor='middle' font-size='18' fill='{_orange}'>"
        f"<tspan x='{(_xs1 + _xs2) / 2 + 10}'>sparse</tspan>"
        f"<tspan x='{(_xs1 + _xs2) / 2 + 10}' dy='22'>autoencoder</tspan></text>"
        f"<rect x='20' y='{_mid - _h_mid / 2}' width='{_bar}' height='{_h_mid}' rx='4' fill='{_blue}'/>"
        f"<text x='{20 + _bar / 2}' y='{_mid + _h_mid / 2 + 30}' text-anchor='middle' font-size='22' "
        f"font-weight='bold' fill='{_blue}'>768</text>"
        + "".join(
            f"<rect x='{_xs2}' y='{_top + k * _cell_h}' width='{_bar}' height='{_cell_h}' "
            f"fill='white' stroke='{_orange}' stroke-width='1.5'/>"
            for k in range(_n_cells)
        )
        + f"<text x='{_xs2 + _bar / 2}' y='{_top + _h_in + 34}' text-anchor='middle' font-size='22' "
        f"font-weight='bold' fill='{_orange}'>24,576</text>"
    )
    _right = mo.Html(
        f"<svg viewBox='0 0 {_xs2 + _bar + 40} {_top + _h_in + 50}' "
        f"style='font-family: monospace; width: 300px; max-height: 70vh;'>{_rsvg}</svg>"
    )

    mo.hstack([_left, _right], justify="space-around", align="center", widths="equal")


@app.cell(hide_code=True)
def _(mo):
    mo.Html(
        """
    <div style="display:flex; flex-direction:column; justify-content:center; height:70vh; padding:0 8%;">
      <blockquote style="border-left:6px solid #e67e22; margin:0; padding:0.2em 0 0.2em 1em; font-size:34px; line-height:1.4; color:#222;">
        SAEs transform <b>dense, entangled</b> activation vectors into higher-dimensional
        <b>sparse</b> representations in which each element likely corresponds to a
        <b style="color:#b35c00;">distinct semantic concept</b>.
      </blockquote>
      <p style="margin:1.2em 0 0 1.2em; font-size:18px; color:#666;">
        Stevens, Chao, Berger-Wolf &amp; Su (2025).
        <a href="https://arxiv.org/abs/2502.06755" target="_blank"><i>Interpretable and Testable Vision Features via Sparse Autoencoders</i></a>
      </p>
    </div>
    """
    )


@app.cell(hide_code=True)
def _(mo):
    _blue, _orange = "#4c78a8", "#f58518"
    _top, _h_big, _h_small, _bar = 150, 340, 70, 28
    _mid = _top + _h_big / 2
    _x_in, _x_z, _x_out = 40, 278, 516
    _n_cells, _active = 24, {3: "cat", 11: "wet", 17: "panic"}
    _cell_h = _h_big / _n_cells

    def _funnel(x1, h1, x2, h2, label):
        return (
            f"<polygon points='{x1},{_mid - h1 / 2} {x2},{_mid - h2 / 2} {x2},{_mid + h2 / 2} {x1},{_mid + h1 / 2}' "
            f"fill='#fdf0e2' stroke='{_orange}' stroke-width='2'/>"
            f"<text x='{(x1 + x2) / 2}' y='{_mid + 6}' text-anchor='middle' font-size='18' fill='{_orange}'>{label}</text>"
        )

    def _small_bar(x, label):
        return (
            f"<rect x='{x}' y='{_mid - _h_small / 2}' width='{_bar}' height='{_h_small}' rx='4' fill='{_blue}'/>"
            f"<text x='{x + _bar / 2}' y='{_mid - _h_small / 2 - 14}' text-anchor='middle' font-size='20' "
            f"fill='{_blue}' font-weight='bold'>{label}</text>"
            f"<text x='{x + _bar / 2}' y='{_mid + _h_small / 2 + 26}' text-anchor='middle' font-size='16' fill='{_blue}'>768</text>"
        )

    # CLIP above: image -> 12 layers; we tap layer 10
    _cat_url = "https://i0.wp.com/catcaresolutions.com/wp-content/uploads/2019/07/funny-wet-cat.jpg?w=880&ssl=1"
    _lx0, _lw, _lstep, _ly, _lh, _tap = 115, 18, 26, 10, 60, 9
    _clip = (
        f"<image href='{_cat_url.replace("&", "&amp;")}' x='{_x_in - 10}' y='{_ly + 5}' width='50' height='50' preserveAspectRatio='xMidYMid slice'/>"
        f"<line x1='{_x_in + 42}' y1='{_ly + _lh / 2}' x2='{_lx0 - 4}' y2='{_ly + _lh / 2}' stroke='#bbb' stroke-width='3'/>"
        + "".join(
            f"<rect x='{_lx0 + i * _lstep}' y='{_ly}' width='{_lw}' height='{_lh}' rx='3' "
            f"fill='{_orange if i == _tap else '#e8eef5'}' stroke='{_orange if i == _tap else _blue}' "
            f"stroke-width='2' opacity='{0.35 if i > _tap else 1}'/>"
            for i in range(12)
        )
        + f"<text x='{_lx0 + 12 * _lstep + 8}' y='{_ly + _lh / 2 + 7}' font-size='20' fill='{_blue}'>CLIP</text>"
        + f"<text x='{_lx0 + _tap * _lstep + _lw / 2}' y='{_ly + _lh + 22}' text-anchor='middle' font-size='14' "
        f"fill='{_orange}'>layer 10</text>"
    )
    _tx = _lx0 + _tap * _lstep + _lw / 2
    _tap_arrow = (
        f"<path d='M {_tx} {_ly + _lh + 30} V {_ly + _lh + 45} H {_x_in + _bar / 2} V {_mid - _h_small / 2 - 40}' "
        f"stroke='{_orange}' stroke-width='2.5' stroke-dasharray='6 4' fill='none' marker-end='url(#tap)'/>"
    )

    _svg = (
        "<defs><marker id='tap' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='5' markerHeight='5' orient='auto'>"
        f"<path d='M0,0 L10,5 L0,10 z' fill='{_orange}'/></marker></defs>"
        + _clip
        + _tap_arrow
        +
        _funnel(_x_in + _bar, _h_small, _x_z, _h_big, "encoder")
        + _funnel(_x_z + _bar, _h_big, _x_out, _h_small, "decoder")
        + _small_bar(_x_in, "x")
        + _small_bar(_x_out, "x̂")
        # sparse latents: only a few are non-zero
        + "".join(
            f"<rect x='{_x_z}' y='{_top + k * _cell_h}' width='{_bar}' height='{_cell_h}' "
            f"fill='{_orange if k in _active else 'white'}' stroke='{_orange}' stroke-width='1.5'/>"
            for k in range(_n_cells)
        )
        + "".join(
            f"<text x='{_x_z + _bar + 8}' y='{_top + (k + 0.5) * _cell_h + 5}' font-size='15' "
            f"font-weight='bold' fill='#b35c00'>{name}</text>"
            for k, name in _active.items()
        )
        + f"<text x='{_x_z + _bar / 2}' y='{_top - 14}' text-anchor='middle' font-size='20' fill='{_orange}' "
        f"font-weight='bold'>z <tspan font-size='16' font-weight='normal'>24,576 </tspan><tspan font-size='18' font-weight='bold'>latents</tspan></text>"
        # compare input and output
        + f"<path d='M {_x_in + _bar / 2} {_mid + _h_small / 2 + 36} C {_x_in + 60} {_top + _h_big + 90}, "
        f"{_x_out - 30} {_top + _h_big + 90}, {_x_out + _bar / 2} {_mid + _h_small / 2 + 36}' "
        f"stroke='#999' stroke-width='2' stroke-dasharray='6 4' fill='none'/>"
        + f"<text x='{(_x_in + _x_out + _bar) / 2}' y='{_top + _h_big + 90}' text-anchor='middle' font-size='16' "
        f"fill='#666'>compare</text>"
    )

    mo.vstack(
        [
            mo.Html(
                f"<svg viewBox='0 0 {_x_out + _bar + 40} {_top + _h_big + 105}' "
                f"style='font-family: monospace; display: block; margin: auto; width: 100%; max-height: 68vh;'>{_svg}</svg>"
            ),
            mo.md(r"""
    $$
    \text{loss} = \underbrace{\lVert x - \hat{x} \rVert^2}_{\text{reconstruct}} + \lambda \underbrace{\lVert z \rVert_1}_{\text{sparse}}
    $$
    """),
        ],
        align="center",
    )


@app.cell(hide_code=True)
def _(mo):
    _rows = [
        ("Persian", "cat", 3.1, 0.4),
        ("Siamese", "cat", 2.6, 0.0),
        ("Bengal", "cat", 2.9, 1.2),
        ("Beagle", "dog", 0.0, 0.9),
        ("Pug", "dog", 0.1, 0.0),
        ("Boxer", "dog", 0.0, 1.1),
    ]
    _cell = "padding: 8px 16px; text-align: center; border: 1px solid #ddd;"
    _hl = "border-left: 3px solid #f58518; border-right: 3px solid #f58518;"

    def _shade(v):
        return f"background: rgba(245, 133, 24, {min(v / 3, 1):.2f});"

    def _label(lab):
        _c = "#4c78a8" if lab == "cat" else "#999"
        return f"<span style='color: {_c}; font-weight: bold;'>{lab}</span>"

    _head = (
        f"<tr><th style='{_cell}'>image</th><th style='{_cell}'>label</th>"
        f"<th style='{_cell}{_hl}'>latent 4227</th><th style='{_cell}'>another latent</th></tr>"
    )
    _body = "".join(
        f"<tr><td style='{_cell}'>{_img}</td><td style='{_cell}'>{_label(_lab)}</td>"
        f"<td style='{_cell}{_hl}{_shade(_a)}'>{_a:.1f}</td>"
        f"<td style='{_cell}{_shade(_b)}'>{_b:.1f}</td></tr>"
        for _img, _lab, _a, _b in _rows
    )

    mo.Html(
        "<table style='border-collapse: collapse; font-family: monospace; font-size: 20px; margin: auto;'>"
        f"{_head}{_body}</table>"
    )


@app.cell(hide_code=True)
def _(mo):
    _title = mo.md(r"""## Exercise: find the "cat" latent""")

    _steps = mo.md(r"""
    1. Load the latents for a few hundred images.
    2. Join each image's label: `cat` or `dog`.
    3. For each latent, compare its activation on cats vs. dogs.
    4. Look at your top latents. Do they mean "cat"? Something else?
    """)

    _code = mo.md(r"""
    Data: <a href="https://huggingface.co/datasets/chuckpr/oxford-pets-clip-sae-latents" target="_blank">chuckpr/oxford-pets-clip-sae-latents</a>

    ```python
    import polars as pl
    base = "hf://datasets/chuckpr/oxford-pets-clip-sae-latents/data"
    images = pl.read_parquet(f"{base}/images.parquet")
    latents = (
        pl.scan_parquet(f"{base}/latents/*.parquet")
        .filter(pl.col("image_id") < 500)
        .collect()
    )
    ```
    """)

    _refs = mo.md(r"""
    <div style="font-size:13px; color:#777; line-height:1.4;">
    Images: <a href="https://www.robots.ox.ac.uk/~vgg/data/pets/" target="_blank">Oxford-IIIT Pet</a> (Parkhi, Vedaldi, Zisserman &amp; Jawahar, 2012).
    SAE: Stevens, Chao, Berger-Wolf &amp; Su (2025). <a href="https://arxiv.org/abs/2502.06755" target="_blank"><i>Interpretable and Testable Vision Features via Sparse Autoencoders</i></a>. arXiv:2502.06755.
    </div>
    """)

    mo.vstack(
        [
            _title,
            mo.hstack([_steps, _code], widths=[2, 3], gap=3, align="start"),
            _refs,
        ],
        gap=2,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.image("public/sae_stripes_latent.png", height=560),
            mo.md(
                '<div style="font-size:13px; color:#777;">Stevens, Chao, Berger-Wolf &amp; Su (2025). '
                '<a href="https://arxiv.org/abs/2502.06755" target="_blank"><i>Interpretable and Testable Vision Features via Sparse Autoencoders</i></a>.</div>'
            ),
        ],
        align="center",
    )


if __name__ == "__main__":
    app.run()
