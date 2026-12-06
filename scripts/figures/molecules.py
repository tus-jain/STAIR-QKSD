import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figures.common import BLUE, apply_style, save
from stair_qksd.store import DATA

NAMES = {"hydride": "hydride", "h_cluster": "H cluster", "h_chain": "H chain", "diatomic": "diatomic", "ab2": r"AB$_2$",
         "a2h4": r"A$_2$H$_4$", "a2h2": r"A$_2$H$_2$", "h_ring": "H ring"}
SPECIAL = {"Dooh": r"D$_{\infty h}$", "Coov": r"C$_{\infty v}$", "other": "other"}


def point_group(s):
    return SPECIAL.get(s, s[0] + (r"$_{\mathrm{%s}}$" % s[1:] if len(s) > 1 else ""))


def main():
    cat = pd.read_csv(DATA / "molecules" / "catalog.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.2))
    t = cat.template.value_counts().sort_values()
    axs[0].barh([NAMES.get(i, i) for i in t.index], t.values, color=BLUE, height=0.7)
    axs[0].set_xlabel("molecules")
    axs[0].set_title("(a) template", loc="left", fontsize=8.6)
    q = cat.qubits.value_counts().sort_index()
    axs[1].bar(q.index.astype(int), q.values, color=BLUE, width=1.4)
    axs[1].set_xlabel("qubits")
    axs[1].set_xticks(q.index.astype(int))
    axs[1].set_title("(b) active space", loc="left", fontsize=8.6)
    axs[2].hist(cat.p0, bins=np.linspace(0, 1, 26), color=BLUE, edgecolor="white", linewidth=0.5)
    axs[2].set_xlabel(r"$p_0$")
    axs[2].set_title("(c) reference weight", loc="left", fontsize=8.6)
    g = cat.topgroup.value_counts()
    g2 = pd.concat([g.iloc[:7], pd.Series({"other": g.iloc[7:].sum()})]).iloc[::-1]
    axs[3].barh([point_group(s) for s in g2.index], g2.values, color=BLUE, height=0.7)
    axs[3].set_xlabel("molecules")
    axs[3].set_title("(d) point group", loc="left", fontsize=8.6)
    for ax in axs:
        ax.tick_params(labelsize=7.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "figB_molecules")
    print(f"{len(cat)} molecules, {cat.formula.nunique()} formulas, {cat.topgroup.nunique()} point groups, "
          f"{int(cat.qubits.min())}-{int(cat.qubits.max())} qubits, bases {cat.basis.value_counts().to_dict()}")


if __name__ == "__main__":
    apply_style()
    main()
