import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import polars as pl

    return (pl,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Example exercise: Intro to sparse autoencoders
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let's read in some latents. I ran all the photos from [Oxford Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) through an image transformer ([CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16)). I captured the output of a hidden layer (block 10 of 12) and ran it through a sparse autoencoder (SAE) described [here](https://huggingface.co/osunlp/SAE_CLIP_24K_ViT-B-16_IN1K) ([paper](https://arxiv.org/abs/2502.06755)). The SAE has 24,576 latents. The table holds latent values for all patches in every image.

    *A "patch" is just a small square of the image. CLIP cuts each image into a 14 x 14 grid, so every image has 196 patches.*

    The full table is big: about 574 million rows, with columns `image_id`, `patch_idx`, `latent` and `value`. Most values are tiny, so we keep only values above 1.

    We cannot work with all the patch latents so let's aggregate by image. I have the code started for you. You need to group by image and latent and select the maximum value. After this step, a latent is "on" for an image if it has a row for that image.

    <details>
    <summary>Hint: why do I need .collect()?</summary>

    `pl.scan_parquet` is *lazy*. It does not read any data. It only builds a plan of the steps you ask for. `.collect()` runs the plan and gives you a DataFrame. Add it as the last step:

    ```python
    latents = (
        pl.scan_parquet(...)
        .filter(...)
        # your group_by and agg here
        .collect()
    )
    ```

    The query reads millions of rows, so it takes a while. Finish your group by first, then add `.collect()`.

    </details>
    """)


@app.cell
def _(pl):
    latents = (
        pl.scan_parquet("hf://datasets/chuckpr/oxford-pets-clip-sae-latents/data/latents/*.parquet")
        .filter(pl.col('value')>1)
        # group by image and latent, and keep the max value
        # then add .collect() to run the query (this takes a while)
    )

    latents
    return (latents,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We also need to load the image labels. The `images` table tells us the `breed` and `species` (cat or dog) of each image.
    """)


@app.cell
def _(pl):
    images = pl.read_parquet('hf://datasets/chuckpr/oxford-pets-clip-sae-latents/data/images.parquet')

    images
    return (images,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now that we have the data, let's find latents that are diagnostic for `cats`.

    In the cell below,
    - join your latents with the image labels on `image_id`,
    - group by `latent`
    - find the fraction of cat and dog images where each latent is "on" (i.e. where we have a value, use `n_total_cats` and `n_total_dogs`)
    - subtract the dog fraction from the cat fraction and sort, so the best cat latents are at the top

    <details>
    <summary>Hint: this is how I got the fraction of images where each latent is on for cats/dogs</summary>

    ```python
    .agg(
        cat_frac=(pl.col('species') == 'cat').sum() / n_total_cats,
        dog_frac=(pl.col('species') == 'dog').sum() / n_total_dogs,
    )
    ```

    </details>
    """)


@app.cell
def _(images, pl):
    n_total_cats = images.filter(pl.col('species') == 'cat').height
    n_total_dogs = images.filter(pl.col('species') == 'dog').height

    n_total_cats, n_total_dogs


@app.cell
def _(latents):
    (
        latents
        # your code here
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Explore on your own

    Open the notebook below in molab. Use it to explore latents and the images where they are on. Pick a latent from your table. What part of the image lights up? Does it match what you expected?

    [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/UNC-BIOS-512/marimo/blob/main/21-sae-cat-latent.py)
    """)


if __name__ == "__main__":
    app.run()
