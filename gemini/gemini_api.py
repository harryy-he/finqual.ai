from google import genai

gemini_key = 'AIzaSyDH_grQD_PxWbrtEHP4qWuWaEH7auCFngw'
gemini_key_2 = 'AIzaSyAYgDKTW7OgKkjityQgC6nNDDlP1lFpSew'

class GeminiAPI:

    def __init__(self):
        self.client = genai.Client(api_key=gemini_key)


    def prompt(self, prompt: str, live_search: bool):

        if live_search:
            config = {
               "tools": [
                    {"google_search": {}}  # optional: for live search
               ]
            }

        else:
            config = {
               "tools": [
               ]
            }

        response = self.client.models.generate_content(
            model="gemini-2.5-flash-lite",  # or gemini-2.5-flash
            contents=prompt,
            config=config
        )

        return response.text


if __name__ == '__main__':

    test = GeminiAPI()
