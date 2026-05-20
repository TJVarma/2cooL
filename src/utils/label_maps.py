# src/utils/label_maps.py
INCIDENT_REC_LIST = [
    "ego-car hits barrier","flying object hit the car","ego-car hit an animal",
    "many cars/pedestrians/cyclists collided","car hits barrier","ego-car hits a pedestrian",
    "animal on the road","car flipped over","ego-car hits a crossing cyclist",
    "vehicle drives into another vehicle","ego-car loses control","scooter on the road",
    "bicycle on road","pedestrian is crossing the street","pedestrian on the road",
    "vehicle hits ego-car","ego-car hits a vehicle","vehicle overtakes","unknown"
]
REC2IDX = {s:i for i,s in enumerate(INCIDENT_REC_LIST)}

SEVERITY_LIST = [
    "0. No Crash",
    "1. Ego-car collided but did not stop",
    "2. Ego-car collided and could not continue moving",
    "3. Ego-car collided with at-least one person or cyclist",
    "4. Other cars collided with person/car/object but ego-car is ok",
    "5. Multiple vehicles collided with ego-car",
    "6. One or Multiple vehicles collided but ego-car is fine"
]
SEV2IDX = {s:i for i,s in enumerate(SEVERITY_LIST)}

# categories used in detections -> 4 channels
DET_CATS = ["vehicle","pedestrian","bicycle","animal"]
CAT2IDX = {c:i for i,c in enumerate(DET_CATS)}

def map_incident_detection(x):
    # expected {-1,0,1} for {No incident, Hazard, Accident}
    return { -1:0, 0:1, 1:2 }.get(int(x), 0)
