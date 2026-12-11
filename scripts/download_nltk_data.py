"""Download the NLTK data packages this project needs.

Run once after installing requirements:
    python scripts/download_nltk_data.py

Downloads: stopwords, wordnet, omw-1.4, averaged_perceptron_tagger_eng.
On a normal machine this works with nltk.download. The bundled
nltk_data/ folder in this checkout is a local copy and is not
committed to git.
"""

import nltk

PACKAGES = ["stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"]

if __name__ == "__main__":
    for package in PACKAGES:
        print("Downloading:", package)
        nltk.download(package)
    print("Done.")
