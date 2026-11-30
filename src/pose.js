export class Pose {
    constructor(id, landmarks = []) {
        this.id = id;
        this.landmarks = landmarks;
    }

    static fromJson(json) {
        const landmarks = json.landmarks;
        return new Pose(
            json.pose_id ?? json.id ?? 0,
            landmarks.map((landmark) => Landmark.fromJson(landmark)),
        );
    }
}

class Landmark {
    constructor(
        id,
        name,
        image_normalized_coords,
        pixels_coords,
        world_meters_coords,
        visibility,
        presence,
    ) {
        this.id = id;
        this.name = name;
        this.image_normalized_coords = image_normalized_coords;
        this.pixels_coords = pixels_coords;
        this.world_meters_coords = world_meters_coords;
        this.visibility = visibility;
        this.presence = presence;
    }

    static fromJson(json) {
        return new Landmark(
            json.id,
            json.name,
            json.image_normalized ? ImageNormalizedCoords.fromJson(json.image_normalized) : null,
            json.pixels ? PixelsCoords.fromJson(json.pixels) : null,
            json.world_meters ? WorldMetersCoords.fromJson(json.world_meters) : null,
            json.visibility ?? null,
            json.presence ?? null,
        );
    }
}

class ImageNormalizedCoords {
    constructor(x, y, z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }

    static fromJson(json) {
        return coordsFromJson(json, ImageNormalizedCoords, "image_normalized");
    }
}

class PixelsCoords {
    constructor(x, y) {
        this.x = x;
        this.y = y;
    }

    static fromJson(json) {
        return coordsFromJson(json, PixelsCoords, "pixels");
    }
}

class WorldMetersCoords {
    constructor(x, y, z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }

    static fromJson(json) {
        return coordsFromJson(json, WorldMetersCoords, "world_meters");
    }
}

function coordsFromJson(json, Type, label) {
    return new Type(json.x, json.y, json.z ?? null);
}

const response = await fetch("../resources/handstand_pose_pose.json");
if (!response.ok) {
    throw new Error(`No se pudo cargar la detección: HTTP ${response.status}`);
}
const detection = await response.json();
if (!Array.isArray(detection.poses)) {
    throw new TypeError("El archivo de detección no contiene un arreglo poses.");
}
const poses = detection.poses.map((data) => Pose.fromJson(data));
const pose = poses[0] ?? null;

console.log(pose);
