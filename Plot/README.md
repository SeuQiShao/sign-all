# Figure reproduction

From this directory, install `requirements.txt` in a Python 3.10+ environment and run the command for the desired figure. The plotting scripts read the included CSV files. Run Fig. S4 with the Fig. 6 directory in place.

| Figure | Subject | Command |
|---|---|---|
| 1 | [SIGN workflow](fig1/README.md) | `python fig1/code/plot_fig1.py` |
| 2 | [Equation discovery](fig2/README.md) | `python fig2/code/replicate_fig2_nature.py` |
| 3 | [Support recovery and coefficient refinement](fig3/README.md) | `python fig3/code/plot_fig3.py` |
| 4 | [Robustness and scalability](fig4/README.md) | `python fig4/code/plot_fig4.py` |
| 5 | [FitzHugh–Nagumo prediction](fig5/README.md) | `python fig5/code/run_fig5.py` |
| 6 | [Sea surface temperature prediction](fig6/README.md) | `python fig6/code/reproduce_figure.py` |
| S1 | [Robustness at two network sizes](figSI1/README.md) | `python figSI1/code/plot_si1.py` |
| S2 | [Basis mismatch](figSI2/README.md) | `python figSI2/code/plot_si2.py` |
| S3 | [Network structure and incomplete observations](figSI3/README.md) | `python figSI3/code/plot_si3.py` |
| S4 | [Supplementary SST diagnostics](figSI4/README.md) | `python figSI4/code/reproduce_figure.py` |

The renderers write PDF, SVG, PNG and TIFF files. The figure guides list the output locations. The optional exporters for Figs. 1 and 3 convert experiment outputs to CSV. Start with the commands above to use the distributed tables.
