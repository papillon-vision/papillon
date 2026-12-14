# Build the Hub packages

Run from the project root with Python 3.13. Choose a new destination directory.

```sh
python -m pip install -r requirements.txt safetensors==0.8.0
python hub/prepare.py build/hub
```

The builder verifies the two original weight files and checks every exported tensor. It writes two self-contained directories and a checksum list in each. It makes no network requests.

* `build/hub/model/` contains the [model card](model.md), SafeTensors weights, PFL1, Python and C inference, and one CC0 photo. The builder checks that the scenario table matches the project README.
* `build/hub/space/` contains the [static Space](space.md), WebAssembly, PFL1 and twelve credited example photos.

Serve the Space locally with `python -m http.server 8000 --bind 127.0.0.1 --directory build/hub/space`. Open the root URL and check the example gallery. Run the commands in the generated model card from `build/hub/model/`.

Each package includes the project license and attribution notice. Keep the photo credits with the examples. The two folders are intended for separate [model](https://huggingface.co/docs/hub/model-cards) and [static Space](https://huggingface.co/docs/hub/spaces-sdks-static) repositories.

From the same checkout, run `python tests/release.py build/hub` to check the table against the measured counts, compare the SafeTensors state with the original checkpoint, verify checksums and run both prediction commands.
