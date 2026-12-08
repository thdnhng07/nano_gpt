"""
Sample from a trained checkpoint (ckpt.pt, written by gpt.py) using temperature
and top-k, or compare several settings side by side.

    python sample.py                                # compare the default grid
    python sample.py --temperature 0.8 --top-k 40   # one sample with these settings
    python sample.py --prompt "ROMEO:" --tokens 500

Each setting's output is also saved to samples/<setting>.txt, and the grid
comparison to samples/comparison.md.
"""
import argparse
import html
import itertools
import os
import re
import shutil
import sys
import textwrap

import torch
from tqdm import tqdm

from gpt import GPTLanguageModel, decode, device, encode, stoi, text

# (temperature, top_k) pairs compared by default
GRID = [
    (0.0, None),  # greedy
    (0.5, None),
    (0.8, None),
    (1.0, None),  # plain sampling, the original behaviour
    (1.3, None),
    (1.0, 5),
    (1.0, 40),
    (0.8, 40),
]

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
TRAIN_WORDS = set(WORD_RE.findall(text.lower()))


def setting_name(temperature, top_k):
    """File-name-safe name for a setting, e.g. greedy, temp0.8, topk40, temp0.8_topk40."""
    if temperature == 0:
        return "greedy"
    if top_k is None:
        return f"temp{float(temperature)}"
    if temperature == 1.0:
        return f"topk{top_k}"
    return f"temp{float(temperature)}_topk{top_k}"


def setting_label(temperature, top_k):
    """Human-readable label for a setting, e.g. 'T=0.8, top-k=40'."""
    if temperature == 0:
        return "greedy (T=0)"
    if top_k is None:
        return f"T={temperature:g}"
    if temperature == 1.0:
        return f"top-k={top_k}"
    return f"T={temperature:g}, top-k={top_k}"


def text_metrics(generated):
    """(real-word fraction, distinct-word fraction) of the generated text."""
    words = WORD_RE.findall(generated.lower())
    if not words:
        return 0.0, 0.0
    real = sum(w in TRAIN_WORDS for w in words) / len(words)
    distinct = len(set(words)) / len(words)
    return real, distinct


def run_setting(model, prompt, tokens, temperature, top_k, seed):
    # reset the RNG so every setting draws from the same random stream
    torch.manual_seed(seed)
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=tokens, temperature=temperature, top_k=top_k)
    generated = decode(out[0, idx.shape[1]:].tolist())
    real, distinct = text_metrics(generated)
    return {
        "name": setting_name(temperature, top_k),
        "label": setting_label(temperature, top_k),
        "text": prompt + generated,
        "real": real,
        "distinct": distinct,
    }


def metrics_line(r):
    return f"real words {r['real']:.0%} | distinct {r['distinct']:.0%}"


def print_columns(results):
    """Print samples next to each other, as many columns as the terminal fits."""
    term_w = shutil.get_terminal_size((120, 40)).columns
    gap = " │ "
    min_w = 36
    ncols = max(1, min(4, (term_w + len(gap)) // (min_w + len(gap))))
    col_w = (term_w - len(gap) * (ncols - 1)) // ncols
    for start in range(0, len(results), ncols):
        blocks = []
        for r in results[start:start + ncols]:
            lines = [r["label"], metrics_line(r), "─" * col_w]
            for line in r["text"].split("\n"):
                lines.extend(textwrap.wrap(line, col_w) or [""])
            blocks.append(lines)
        for row in itertools.zip_longest(*blocks, fillvalue=""):
            print(gap.join(cell.ljust(col_w) for cell in row).rstrip())
        print()


def write_txt(r, out_dir):
    path = os.path.join(out_dir, f"{r['name']}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(r["text"])
    return path


def write_markdown(results, path, args):
    lines = [
        "# Sampling comparison",
        "",
        f"Checkpoint `{args.ckpt}` · prompt `{args.prompt!r}` · "
        f"{args.tokens} tokens · seed {args.seed} (same seed for every setting)",
        "",
        "- **Real-word %**: share of generated words that also appear in input.txt (coherence).",
        "- **Distinct-word %**: unique words / total words (diversity; low means repetition).",
        "",
        "| Setting | File | Real-word % | Distinct-word % |",
        "|---|---|---:|---:|",
    ]
    for r in results:
        lines.append(f"| {r['label']} | [{r['name']}.txt]({r['name']}.txt) "
                     f"| {r['real']:.1%} | {r['distinct']:.1%} |")
    lines += ["", "<table>"]
    for i in range(0, len(results), 2):
        pair = results[i:i + 2]
        lines.append("<tr>" + "".join(
            f"<th>{html.escape(r['label'])}<br><sub>{html.escape(metrics_line(r))}</sub></th>"
            for r in pair) + "</tr>")
        # <br> instead of newlines keeps each row on one line, so blank lines in the
        # sample can't end the HTML block early when the markdown is rendered
        lines.append("<tr>" + "".join(
            f'<td valign="top"><pre>{html.escape(r["text"]).replace(chr(10), "<br>")}</pre></td>'
            for r in pair) + "</tr>")
    lines += ["</table>", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default="ckpt.pt", help="checkpoint written by gpt.py")
    parser.add_argument("--prompt", default="\n", help="starting text (\\n for newline); default is a newline")
    parser.add_argument("--tokens", type=int, default=10000, help="characters to generate per setting")
    parser.add_argument("--seed", type=int, default=1337, help="RNG seed, reused for every setting")
    parser.add_argument("--temperature", type=float, help="0 = greedy, <1 sharper, >1 flatter (single-sample mode)")
    parser.add_argument("--top-k", type=int, help="only sample from the k most likely characters (single-sample mode)")
    parser.add_argument("--out-dir", default="samples", help="where the .txt and .md files go")
    args = parser.parse_args()
    args.prompt = args.prompt.replace("\\n", "\n")

    unknown = sorted(set(args.prompt) - set(stoi))
    if unknown:
        sys.exit(f"prompt contains characters the model has never seen: {unknown}")
    if not os.path.exists(args.ckpt):
        sys.exit(f"no checkpoint at {args.ckpt}; run `python gpt.py` first to train and save one")

    model = GPTLanguageModel().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()
    os.makedirs(args.out_dir, exist_ok=True)

    single = args.temperature is not None or args.top_k is not None
    if single:
        temperature = 1.0 if args.temperature is None else args.temperature
        r = run_setting(model, args.prompt, args.tokens, temperature, args.top_k, args.seed)
        print(f"{r['label']}  ({metrics_line(r)})\n")
        print(r["text"])
        print(f"\nsaved {write_txt(r, args.out_dir)}")
        return

    print(f"device {device} · {len(GRID)} settings · {args.tokens} tokens each · seed {args.seed}\n")
    results = [run_setting(model, args.prompt, args.tokens, t, k, args.seed) for t, k in tqdm(GRID, desc="settings")]
    print_columns(results)
    for r in results:
        write_txt(r, args.out_dir)
    md_path = os.path.join(args.out_dir, "comparison.md")
    write_markdown(results, md_path, args)
    print(f"saved {len(results)} .txt files and {md_path} in {args.out_dir}/")


if __name__ == "__main__":
    main()
