# Part II · Transformer Encoders for Beginners

Part II has a title slide and five teaching slides on transformer encoders. It closes with two slides on why an accurate reconstruction can still leave posterior uncertainty undetermined. The three slides on neural posterior estimation appear in Part IV in [part4.md](../part4.md).

## Present

Use Node.js 22.22 or later. From this folder, run

```sh
npm install
npm run dev
```

Open the local URL printed by Slidev. Move through the reveals with the right arrow. Open the presenter view for the speaking cues and source references.

## Add the section to an existing Slidev project

1. Copy both `public/figures/astromer/` and `public/figures/encoders/` into your project’s `public/figures/` directory.
2. Copy `style.css` as `astromer-part-2.css` beside your existing stylesheet. Add `@import './astromer-part-2.css';` at the top of the project's `style.css`. Install `@fontsource/inter` with `npm install @fontsource/inter` if needed.
3. Put the two Markdown files in `part-2/` next to the main `slides.md`. Include the chapter where Part II begins and the appendix at the end of the talk. The standalone Part II preview omits the appendix.

```yaml
---
src: ./part-2/part-2.md
---

---
src: ./part-2/appendix.md
---
```

## Figures

The chapter uses editable LaTeX and inline Vue charts. The original ASTROMER figures remain under `public/figures/astromer/`. Run `python figures.py` with NumPy and Matplotlib to regenerate the light curve, pooled features, depth weights and Gaussian illustration. The script reads small CSV files in `data/`. Inter is the preferred typeface.

- The light curve and pooled features belong to validation curve 1338 in the M0 run. The curve uses the fourth child of SeedSequence(42), following Notebook 02. The feature plot displays the first eight coordinates in their original order.
- The seven normalized weights come from the 50,000-simulation M0 run in Notebook 11. The file records the four decimal places printed in that run.
- The attention weights, time-series examples in the tutorial and Gaussian illustration are illustrative.
- The final comparison uses the middle panel of the original figure from Notebook 11. The entire panel image is available in `public/figures/astromer/validation.png`. Its generating pair is approximately (−0.657, 1.710). This is a single validation example, chosen by noise level.


## Illustrations

The built-in OpenAI ImageGen tool created `public/figures/encoders/dachshund-cartoon.png`. The three rows show the ball example and both directions of the chase. The slide credits [kbeis, “Dog Chasing a Cat”, Getty Images 1409678456](https://www.gettyimages.ch/detail/illustration/dog-chasing-a-cat-lizenfreie-illustration/1409678456) as the style reference.

### ImageGen prompt

> Create a brand new illustration sheet of three separate cartoon vignettes. Match the attached style reference by kbeis: lively clean editorial vector cartoon with thick tapered black ink outlines, simplified flat patches of warm orange and white, mid-gray tabby stripes, high-contrast black cartoon features, tiny pink tongues, energetic speed strokes, subtle lilac-gray flat ground shadow, bright white background. Do not reproduce the exact poses or layout of the reference. The dog in these new drawings is a very long, low orange and white DACHSHUND with a long black-tipped snout, comically short legs, long floppy orange ears, a red collar and yellow tag. The cat is a slim gray striped tabby. CHARACTER CONSISTENCY essential. Three horizontal strips STACKED VERTICALLY on a single SQUARE white canvas, like a contact sheet with 1 column and 3 equal height rows. Entire bodies must fit with clear white gutters between rows. No grid, no dividers, no text, numbers, logos or lettering. No decorative background or border.
> TOP THIRD at y=16%: just one dachshund on the left looking down, a curious expression, dropping a small purple rubber ball bouncing just in front of its nose to the right. No cat in this row. Centre this dog and ball as a group.
> MIDDLE THIRD at y=50%: exactly two animals both running RIGHT. An eager dachshund on the LEFT joyfully chases a startled gray cat ahead on the RIGHT. They are leaping forward at full horizontal stretch. Entire action fits from left to right in one row with tails and paws uncropped. The two bodies almost touch.
> BOTTOM THIRD at y=83%: exactly two animals, running RIGHT again. Reverse the chase! The small gray striped cat on the LEFT with a determined grin chases the panicking dachshund ahead on the RIGHT. The fleeing dog's ears fly back in a hilarious expression of surprise. Both fully visible. Each row should be a wide low landscape 3.5:1 drawing, all on pure white. Three dogs total, two cats, one ball.
