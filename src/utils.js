// src/utils.js
import { pipeWidth, pipeGap } from './Pipes.js';

/**
 * Checks if the bird collides with any pipe or the boundaries.
 * @param {Object} bird - Bird object with x, y, width, height
 * @param {Array} pipes - Array of pipe objects (each has x, center)
 * @param {number} canvasHeight - Height of the game screen
 * @returns {boolean} True if collision occurred.
 */
export function isColliding(bird, pipes, canvasHeight) {
    const box = typeof bird.getHitbox === 'function'
        ? bird.getHitbox()
        : {
            left: bird.x - bird.width / 2,
            right: bird.x + bird.width / 2,
            top: bird.y - bird.height / 2,
            bottom: bird.y + bird.height / 2
        };

    // 1. Check Floor/Ceiling Collision
    if (box.top < 0 || box.bottom > canvasHeight) {
        return true;
    }

    // 2. Check Pipe Collision (AABB Logic)
    for (const pipe of pipes) {
        const topPipeEnd = pipe.center - (pipeGap / 2);
        const bottomPipeStart = pipe.center + (pipeGap / 2);

        // A. Horizontal Check (Are the objects close enough horizontally?)
        if (box.right > pipe.x && box.left < pipe.x + pipeWidth) {

            // B. Vertical Check (Did the bird hit the solid part of the pipe?)
            if (box.top < topPipeEnd) {
                return true;
            }
            if (box.bottom > bottomPipeStart) {
                return true;
            }
        }
    }

    return false;
}