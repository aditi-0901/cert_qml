"""Build the pipeline architecture diagram as a proper Graphviz PNG.

The source .dot file is kept next to the PNG so the diagram can be edited
and re-rendered without any image-generation tool.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_advanced"

DOT = r'''
digraph QMLPipeline {
  graph [rankdir=LR, splines=spline, nodesep=0.18, ranksep=0.26,
         pad="0.08,0.08", bgcolor="white", fontname="Helvetica"];
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=9.5,
        margin="0.08,0.05", penwidth=1.1, color="#5b8fa8",
        fillcolor="white", fontcolor="#1b1f23"];
  edge [color="#14506e", penwidth=1.25, arrowsize=0.62,
        fontname="Helvetica", fontsize=7.6, fontcolor="#14506e"];

  req  [label=<<B>User Request</B><BR/><FONT POINT-SIZE="7.8">8 numeric indicators</FONT><BR/><FONT POINT-SIZE="7.8">x&#8321;, &#8230;, x&#8328;</FONT>>];
  enc  [label=<<B>Feature Encoding</B><BR/><FONT POINT-SIZE="7.8">min&#8211;max scale [0, 1]</FONT><BR/><FONT POINT-SIZE="7.8">&#952;&#7522; = (&#960;/2) x&#7522;</FONT>>];
  vqc  [label=<<B>Variational Quantum Circuit</B><BR/><FONT POINT-SIZE="7.8">8 qubits &#183; 2 blocks</FONT><BR/><FONT POINT-SIZE="7.8">data re-uploading</FONT><BR/><FONT POINT-SIZE="7.8">CZ ring &#183; 865 parameters</FONT>>,
        fillcolor="#eaf3f7", color="#14506e", penwidth=1.5];
  read [label=<<B>Measurement &amp; Readout</B><BR/><FONT POINT-SIZE="7.8">z&#7522; = &#10216;Z&#7522;&#10217;</FONT><BR/><FONT POINT-SIZE="7.8">head 8&#8594;32&#8594;16</FONT><BR/><FONT POINT-SIZE="7.8">sigmoid &#8594; p</FONT>>];
  dec  [label=<<B>Threshold Decision</B><BR/><FONT POINT-SIZE="7.8">deny if p &#8805; &#964;*</FONT><BR/><FONT POINT-SIZE="7.8">allow otherwise</FONT><BR/><FONT POINT-SIZE="7.8">block before access</FONT>>];
  val  [label=<<B>Validation Split</B><BR/><FONT POINT-SIZE="7.8">select &#964;* by F1</FONT><BR/><FONT POINT-SIZE="7.8">keep best checkpoint</FONT><BR/><FONT POINT-SIZE="7.8">test split used once</FONT>>,
        style="rounded,dashed,filled", color="#7f8c99", fillcolor="#f5f8fa", fontcolor="#2b3137"];
  qkd  [label=<<B>QKD Alert Channel</B><BR/><FONT POINT-SIZE="7.8">protected alert to security team</FONT>>,
        style="rounded,filled", color="#a85a5a", fillcolor="#fbefef"];

  req -> enc -> vqc -> read -> dec;
  dec -> qkd [label=" if denied", style=dashed, color="#a85a5a", fontcolor="#a85a5a"];

  val -> vqc [style=dashed, color="#7f8c99", label=" checkpoint", fontcolor="#5d6b75", constraint=false];
  val -> dec [style=dashed, color="#7f8c99", label=" threshold &#964;*", fontcolor="#5d6b75", constraint=false];

  {rank=same; vqc; val;}
  {rank=same; dec; qkd;}
}
'''

def main() -> None:
    dot_path = OUT / "fig_qml_pipeline.dot"
    png_path = OUT / "fig_qml_pipeline.png"
    dot_path.write_text(DOT.strip() + "\n")
    subprocess.run(
        ["dot", "-Tpng", str(dot_path), "-Gdpi=300", "-o", str(png_path)],
        check=True,
    )
    print(f"wrote {png_path.name} and {dot_path.name}")


if __name__ == "__main__":
    main()
