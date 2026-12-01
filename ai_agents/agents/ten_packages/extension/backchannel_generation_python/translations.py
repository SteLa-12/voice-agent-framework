import argostranslate.package
import argostranslate.translate
import time

from_code = "nl"
to_code = "en"

# Download and install Argos Translate package
argostranslate.package.update_package_index()
available_packages = argostranslate.package.get_available_packages()
package_to_install = next(
    filter(
        lambda x: x.from_code == from_code and x.to_code == to_code, available_packages
    )
)
argostranslate.package.install_from_path(package_to_install.download())

print("Starting translation...")
start_time = time.time()
# Translate
translatedText = argostranslate.translate.translate("Hallo, met mij gaat het goed. Ik ben naar de winkel geweest deze week", from_code, to_code)
print(f"Translation time: {(time.time() - start_time) * 1000}ms")
print(translatedText)
# '¡Hola Mundo!'