from app.pipeline.live_pipeline import LiveANPRPipeline


if __name__ == "__main__":
    pipeline = LiveANPRPipeline.from_config("config/settings.yaml")
    pipeline.run()
