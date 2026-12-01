// src/Bird.js

// Define bird properties using a class for better structure
export class Bird {
    constructor(x, y, radius, color, width, height, getCurrentState, gameState, imagePath) {
        this.x = x;
        this.y = y;
        this.radius = radius;
        this.color = color;
        this.width = width;
        this.height = height;
        this.velocity = 0; // Initial fall velocity
        this.rotation = 0; // Current rotation

        this.getCurrentState = getCurrentState; // Function to get current state
        this.gameState = gameState;

        // Load image asset
        this.image = new Image();
        // NOTE: Paths are relative to index.html when served by the browser
        this.image.src = imagePath;

        this.dead = false;
    }

    draw(ctx) {
        ctx.save();
        ctx.translate(this.x, this.y);
        ctx.rotate(this.rotation);

        // Draw the image, centered on bird.x, bird.y
        ctx.drawImage(
            this.image,
            -this.width / 2,
            -this.height / 2,
            this.width,
            this.height
        );
        ctx.restore();
    }

    // Public method to trigger an immediate flap action
    triggerFlapAction() {
        // Only allow flapping when the game is actively playing
        if (this.getCurrentState() === this.gameState.start && !this.dead) {
            const jumpPower = (window.gameConfig && window.gameConfig.jumpPower) ?? 3.8;
            this.velocity = -jumpPower;
        }
    }

    // Updates position based on velocity and gravity
    update() {
        this.y = this.y + this.velocity;

        // Simple gravity: accelerate downward up to terminal velocity
        if (this.velocity < 6) {
            const gravity = (window.gameConfig && window.gameConfig.gravity) ?? 0.125;
            this.velocity += gravity;
        }

        // Smooth rotation: flap up tilts -25 degrees, falling tilts +90 degrees
        const maxUpAngle = -25 * Math.PI / 180;
        const maxDownAngle = 90 * Math.PI / 180;

        let targetAngle = (this.velocity / 10) * maxDownAngle;
        targetAngle = Math.max(maxUpAngle, Math.min(maxDownAngle, targetAngle));

        const rotationSpeed = 0.1;
        this.rotation += (targetAngle - this.rotation) * rotationSpeed;
    }
}
