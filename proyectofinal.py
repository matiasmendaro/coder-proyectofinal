from google import genai
from google.genai import types
import os
from dotenv import load_dotenv
from google.colab import userdata
load_dotenv()

client = genai.Client(api_key=userdata.get('GOOGLE_API_KEY'))

generate_content_config = types.GenerateContentConfig(
    temperature=0,
    thinking_config = types.ThinkingConfig(
        thinking_budget=-1,
    ),
)

user_profile = {
    "plazo": "Corto Plazo (1 a 2 meses)",
    "perfil_riesgo": "Agresivo",
    "monto": "1500000 ARS"
}
print(f"Perfil de Usuario:")
print(f" - Perfil: {user_profile['perfil_riesgo']}")
print(f" - Plazo: {user_profile['plazo']}")
print(f" - Monto: {user_profile['monto']}")

historial_conversacion = []
prompt_avanzado = f"Actúa como un experto financiero en Argentina. Tu objetivo es crear una propuesta de cartera de inversión educativa y clara para un usuario con un perfil {user_profile['perfil_riesgo']} que quiere invertir {user_profile['monto']} a {user_profile['plazo']}. Da una respuesta resumida y concisa en no mas de 5 renglones."

mensaje_inicial = types.Content(
        role="user",
        parts=[
            types.Part.from_text(text=prompt_avanzado),
        ],
    )

historial_conversacion.append(mensaje_inicial)

respuesta = ""
for chunk in client.models.generate_content_stream(
    model="gemini-2.5-flash",
    contents=historial_conversacion,
    config=generate_content_config,
):
    print(chunk.text, end="")
    respuesta += chunk.text

historial_conversacion.append(
    types.Content(
        role="model",
        parts=[types.Part.from_text(text=respuesta)]
    )
)


prompt_2 = f"De la respuesta anterior define un único instrumento financiero. El formato de la respuesta no debe superar las 4 palabras teniendo prioridad el instrumento elegido, perfil inversor, plazo y monto"

mensaje_iteracion = types.Content(
      role="user",
      parts=[
          types.Part.from_text(text=prompt_2),
      ],
  )

historial_conversacion.append(mensaje_iteracion)


respuesta2 = ""
for chunk in client.models.generate_content_stream(
    model="gemini-2.5-flash",
    contents=historial_conversacion,
    config=generate_content_config,
):
    print(chunk.text, end="")
    respuesta2 += chunk.text

historial_conversacion.append(
    types.Content(
        role="model",
        parts=[types.Part.from_text(text=respuesta2)]
    )
)

#MODELO TEXTO-IMAGEN: Ver Prompt y response de Gemini en Google Colab

