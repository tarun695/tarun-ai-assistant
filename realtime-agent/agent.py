import asyncio
import os
import httpx

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
    inference,
)

from livekit.plugins import synthesia


load_dotenv(".env.local")


SPRING_AVATAR_URL = os.getenv(
    "SPRING_AVATAR_URL",
    "http://localhost:8080/api/avatar/ask"
)

# Optional: leave SYNTHESIA_AVATAR_ID empty for voice-only mode (no face).
AVATAR_ID = os.getenv("SYNTHESIA_AVATAR_ID", "").strip()
# Optional: leave CARTESIA_VOICE_ID empty to use the model's default voice.
VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "").strip()

server = AgentServer()

# Call the Spring Brain
async def process_question(
        session: AgentSession,
        question: str):

    print("USER:", question)

    try:
        async with httpx.AsyncClient() as client:

            response = await client.post(
                SPRING_AVATAR_URL,
                json={
                    "question": question
                },
                timeout=60.0
            )

            response.raise_for_status()

            answer = response.json()["answer"]

            print("SPRING:", answer)

            session.say(
                answer,
                allow_interruptions=True
            )

    except Exception as error:

        print("ERROR:", error)

        session.say(
            "Sorry, abhi answer generate karne me problem aa rhi hai."
        )

@server.rtc_session()
async def entrypoint(ctx: JobContext):

    await ctx.connect()

    session = AgentSession(

        stt=inference.STT(
            model="deepgram/nova-3",
            language="multi"
        ),

        tts=inference.TTS(
            model="cartesia/sonic-3.6",
            language="hi",
            **({"voice": VOICE_ID} if VOICE_ID else {})
        )
    )

    @session.on("user_input_transcribed")
    def on_user_input_transcribed(event):

        if event.is_final and event.transcript.strip():
            asyncio.create_task(process_question(session, event.transcript))

    if AVATAR_ID:
        print("SYNTHESIA AVATAR ID:", AVATAR_ID)

        avatar = synthesia.AvatarSession(synthesia.AvatarConfig(avatar_ids=[AVATAR_ID]))

        await avatar.start(session, room=ctx.room)
    else:
        print("VOICE-ONLY MODE: no SYNTHESIA_AVATAR_ID set, skipping the avatar face")

    await session.start(
        agent=Agent(
            instructions="""
            You are the realtime voice adapter
            for Tarun's AI assistant.

            Do not generate answers yourself.

            The Spring Boot service is responsible
            for all AI reasoning and knowledge.
            """
        ),
        room=ctx.room
    )

if __name__ == "__main__":
    cli.run_app(server)