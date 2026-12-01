import enum

class BackchannelType(enum.Enum):
    # Define the different types of backchannels as enum members
    YEAH = "yeah"
    MHM = "mhmm"
    OKAY = "okay"
    OH = "oh"
    RIGHT = "right"
    MM = "mm"
    UH_HUH = "uhhuh"
    UH = "uh"
    YES = "yes"
    WOW = "wow"

    @staticmethod
    def type_from_string(s: str) -> "BackchannelType":
        """Convert string from backchannel predictor into a backchannel type

        Args:
            s (str): output from the backchannel predictor, e.g. "isnt it", "oh really?", "uh-huh", etc.

        Raises:
            ValueError: Raised if the input string does not correspond to any known backchannel type

        Returns:
            BackchannelType: The corresponding backchannel type
        """
        s = s.strip("?").lower().replace(" ", "_").replace(",", "")
        for bc_type in BackchannelType:
            if bc_type.value == s:
                return bc_type
        raise ValueError(f"Unknown backchannel type: {s}")
    
    @staticmethod
    def get_continuers() -> list["BackchannelType"]:
        """Retrieve a list of backchannel types that are considered continuers, which can be used to determine whether to send a backchannel or not

        Returns:
            list[BackchannelType]: List of backchannel types that are considered continuers
        """
        return [
            BackchannelType.YEAH,
            BackchannelType.MHM,
            BackchannelType.UH_HUH,
            BackchannelType.MM,
            BackchannelType.UH,
        ]
    
    @staticmethod
    def get_assessments() -> list["BackchannelType"]:
        """Retrieve a list of backchannel types that are considered assessments, which can be used for the backchannel prediction model to select from

        Returns:
            list[BackchannelType]: List of backchannel types that are considered assessments
        """
        return list(set(BackchannelType.__members__.values()) - set(BackchannelType.get_continuers()))
    
    def translate_to_english(self) -> str:
        """Translating the backchannel type into a known english representation for TTS

        Returns:
            str: English translation of the backchannel type, used for converting into speech
        """
        translations = {
            BackchannelType.YEAH: "yeah,...",
            BackchannelType.MHM: "mhm",
            BackchannelType.OKAY: "okay...",
            BackchannelType.OH: "oh?",
            BackchannelType.RIGHT: "right",
            BackchannelType.MM: "hmm...",
            BackchannelType.UH_HUH: "uh-huh",
            BackchannelType.UH: "uh...",
            BackchannelType.YES: "yes",
            BackchannelType.WOW: "wow...",
        }
        return translations.get(self, self.value)

    def translate_to_dutch(self) -> str:
        """Translating the backchannel type into a known dutch representation for TTS

        Returns:
            str: Dutch translation of the backchannel type, used for converting into speech
        """
        translations = {
            BackchannelType.YEAH: "ja",
            BackchannelType.MHM: "mhm",
            BackchannelType.OKAY: "Oké...",
            BackchannelType.OH: "oh",
            BackchannelType.RIGHT: "juist...",
            BackchannelType.MM: "hmm.",
            BackchannelType.UH_HUH: "uh-huh",
            BackchannelType.UH: "euhm...",
            BackchannelType.YES: "ja",
            BackchannelType.WOW: "wow...",
        }
        return translations.get(self, self.value)
    
    def translate(self, language_code: str) -> str:
        """Translating the backchannel type into a known representation for TTS based on the given language code

        Args:
            language_code (str): Language code to translate to, e.g. "en" for English, "nl" for Dutch, etc.

        Returns:
            str: Translation of the backchannel type, used for converting into speech
        """
        if language_code == "en":
            return self.translate_to_english()
        elif language_code == "nl":
            return self.translate_to_dutch()
        else:
            # Default to English if language code is not recognized
            return self.translate_to_english()