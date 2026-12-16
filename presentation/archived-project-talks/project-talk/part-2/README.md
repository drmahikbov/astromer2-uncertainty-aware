# Part II · ASTROMER and neural posterior estimation

The eight slides continue Part I. The section runs independently and has no second title page.

## Present

Use Node.js 22.22 or later. From this folder, run

```sh
npm install
npm run dev
```

Open the local URL printed by Slidev. Move through the reveals with the right arrow. Open the presenter view for the speaking cues and source references. The PDF preview shows each slide after its final reveal.

## Add the section to an existing Slidev project

1. Copy `public/figures/astromer/` into your project's `public/figures/` directory.
2. Copy `style.css` as `astromer-part-2.css` beside your existing stylesheet. Add `@import './astromer-part-2.css';` at the top of the project's `style.css`. Install `@fontsource/inter` with `npm install @fontsource/inter` if needed.
3. To append the slides, add the following block after your last slide, followed by everything from the first heading of `part-2.md` onwards. Keep your original deck's opening configuration.

```yaml
---
layout: default
class: astromer-ii observation
---
```

## Figures

The Markdown uses relative project assets under `public/figures/astromer/`. All equations are editable LaTeX. The first four figures can be regenerated with `python figures.py` using NumPy and Matplotlib. The script reads small CSV files in `data/`. Inter is the preferred typeface.

- The light curve and pooled features belong to validation curve 1338 in the M0 run. The curve uses the fourth child of SeedSequence(42), following Notebook 02. The feature plot displays the first eight coordinates in their original order.
- The seven normalized weights come from the 50,000-simulation M0 run in Notebook 11. The file records the four decimal places printed in that run.
- The three-observation calculation and Gaussian illustration are teaching examples.
- The final comparison uses the middle panel of the original figure from Notebook 11. The entire panel image is available in `public/figures/astromer/validation.png`. Its generating pair is approximately (−0.657, 1.710). This is a single validation example, chosen by noise level.
