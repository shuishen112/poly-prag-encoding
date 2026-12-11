# Poly-PRAG paper presentation

[Open the presentation](https://shuishen112.github.io/poly-prag-encoding/)

[Presenter view with English notes](https://shuishen112.github.io/poly-prag-encoding/#/presenter/1)

A 20-minute English talk with 17 main slides and three backup slides. It includes recorded success and failure cases from the local PopQA evaluation. Slides 11-16 develop the LDA perspective through conceptual mixtures, shared parameter factors and proposed transfer experiments. The illustrative topic weights are not measured results. Exploratory numerical diagnostics remain in backup.

This branch contains the static GitHub Pages deployment. Editable Slidev source, metrics, case provenance, fonts and asset licenses are in `source/`. The research code is on the `main` branch.

To rebuild for this project URL, run `npm ci` and `npm run build -- --base /poly-prag-encoding/` in `source/`. Deploy the generated `dist/` files at this branch root and retain `.nojekyll`.
