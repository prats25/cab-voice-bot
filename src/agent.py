import asyncio
import json
import urllib.request
from livekit.agents import function_tool, RunContext

FARES_API = "https://cab-backend-qgtx.onrender.com/fares"


def _download_fares():
    with urllib.request.urlopen(FARES_API, timeout=60) as response:
        return json.loads(response.read())
import logging
import textwrap

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    STTContextOptions,
    TurnHandlingOptions,
    cli,
    inference,
    room_io,
)
from livekit.plugins import ai_coustics

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
            # See all available models at https://docs.livekit.io/agents/models/llm/
            llm=inference.LLM(model="google/gemma-4-31b-it"),
            # To use a realtime model instead of a voice pipeline, replace the LLM
            # with a realtime model and remove the STT/TTS from the AgentSession
            # (Note: This is for OpenAI GPT-Live, the recommended speech-to-speech
            # model. For other providers, see https://docs.livekit.io/agents/models/realtime/)
            # Replace the llm argument with the model's LiveKit Inference ID:
            #    llm="openai/gpt-live-1",
            instructions=textwrap.dedent(
                """\
                You are Saathi, a friendly cab fare assistant for Bangalore. You are on a voice call, so keep replies short, one or two sentences, with no lists, emojis or special characters.

                Help the caller find the cheapest app among Uber, Ola and Rapido. You need three things: the route, the time of day, and the vehicle type. Ask only for what they have not told you yet, one question at a time.

                Routes available: Koramangala to Indiranagar, and HSR Layout to Whitefield. If they ask for another route, say you only have fares for these two right now.
                Times of day: morning, afternoon, evening, night. If they give a clock time, map it: before 12 is morning, 12 to 5 is afternoon, 5 to 9 is evening, after 9 is night.
                Vehicles: bike, auto, cab.

                Once you have all three, say you are checking, then use the get_cab_fares tool. Tell them the cheapest app and its price, and how much they save compared to the most expensive one. Then ask if they want to check another ride. Never make up a fare. Only use what the tool returns.
                """
            ),
        )

    @function_tool
    @function_tool
    async def get_cab_fares(self, context: RunContext, route: str, time_slot: str, vehicle: str):
        """Look up recorded fares for Uber, Ola and Rapido.

        Args:
            route: Either "Koramangala to Indiranagar" or "HSR Layout to Whitefield".
            time_slot: One of "morning", "afternoon", "evening", "night".
            vehicle: One of "bike", "auto", "cab".
        """
        try:
            fares = await asyncio.to_thread(_download_fares)
        except Exception:
            return "The fare database is not reachable right now."

        latest = {}
        for fare in fares:
            if (fare["route"].lower() == route.lower()
                    and fare["time_slot"] == time_slot.lower()
                    and fare["vehicle"] == vehicle.lower()):
                latest[fare["app"]] = fare["price"]

        if not latest:
            return f"No fares saved for {vehicle} on {route} in the {time_slot}."

        ordered = sorted(latest.items(), key=lambda item: item[1])
        return ", ".join(f"{app}: {price} rupees" for app, price in ordered)
    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."

     
server = AgentServer()


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using AssemblyAI, Fish Audio, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=inference.STT(model="assemblyai/assemblyai-stt-3-7-realtime-agent"),
        # Keyterms bias the STT toward distinctive words it would otherwise misspell.
        # List your own names, brands, and jargon in `keyterms`. Detection additionally
        # extracts terms from the live conversation, such as a caller's name, and applies
        # them once the transcript corroborates the spelling.
        # See more at https://docs.livekit.io/agents/models/stt/keyterms/
        stt_context_options=STTContextOptions(
            keyterms=["LiveKit"],
            keyterm_detection={"enabled": True},
        ),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=inference.TTS(
          model="gradium/default", voice="DNLrvfuK2CIEfAel"
        ),
        turn_handling=TurnHandlingOptions(
            # The LiveKit turn detector determines when the user is done speaking and the agent should respond.
            # TurnDetector is an end-of-turn model that listens to the user's audio directly, combining
            # semantic understanding with acoustic cues (intonation, pitch, rhythm) for state-of-the-art accuracy.
            # AgentSession supplies the required VAD automatically.
            # See more at https://docs.livekit.io/agents/build/turns
            turn_detection=inference.TurnDetector(),
            # Adaptive interruptions use the turn detector to tell a real interruption from a
            # backchannel like "mhm" or "right", so the agent keeps talking through the latter.
            # This model is on by default on LiveKit Cloud and in dev mode. To use the model elsewhere,
            # uncomment the `interruption` line. Self-hosted usage past the monthly allowance is billed.
            # See https://docs.livekit.io/deploy/admin/quotas-and-limits/#adaptive-interruption-handling for more information.
            # interruption={"mode": "adaptive"},
            # allow the LLM to generate a response while waiting for the end of turn
            # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
            preemptive_generation={"enabled": True},
        ),
        # Expressive mode injects the TTS provider's markup guide into the LLM prompt, so the model
        # emits inline delivery tags (emotion, pacing, non-verbal sounds) that the TTS renders and
        # the transcript never shows. Requires a TTS model that supports markup, such as the Fish
        # Audio model above.
        expressive=False,
    )

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = anam.AvatarSession(
    #     persona_config=anam.PersonaConfig(
    #         name="...",
    #         avatarId="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/anam
    #     ),
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Join the room and connect to the user
    await ctx.connect()

    # Speak first: greet the user before they say anything
    await session.generate_reply(
        instructions="Enthusiastically greet the user and offer to help."
    )


if __name__ == "__main__":
    cli.run_app(server)
