import nltk
import ssl

# Create an unverified SSL context to bypass the error
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Try downloading the packages again
nltk.download('punkt')
nltk.download('punkt_tab')  # Required for newer NLTK versions
