class BarrierController:
    def open(self, plate: str, event_id: str) -> None:
        print(f"BARRIER OPEN REQUESTED: {plate} | {event_id}")
