//
// Optional virtual reality output, implemented with OpenXR.
//
// When enabled (VR/Enabled pref) and a runtime is available, each frame the 3D scene
// is also rendered once per eye into the headset. 2D UI is shown on a floating panel in front of the player.
// Motion controllers drive the mouse (laser pointer + trigger) and camera movement. The desktop window keeps working as normal.
//
// Only compiled when the build finds OpenXR (GENGINE_XR). Currently requires OpenGL via GLX (X11 or XWayland).
//
#pragma once
#include <functional>

#include "Matrix4.h"
#include "Vector2.h"

class Ray;

namespace XR
{
    // Must be called after the graphics API is initialized (an OpenGL context must be current).
    // Returns false if VR is disabled, unsupported in this build, or no headset/runtime is available.
    bool Init();
    void Shutdown();

    // True if a headset session is running, so frames should be submitted to it.
    bool Active();

    // Renders one frame to the headset.
    // "worldToTracking" places the player's tracked space in the world (usually the game camera's view matrix).
    // "renderView" is called once per eye with that eye's render target bound and cleared. It may be empty if there's no 3D scene to show.
    // "renderPanel" is called with the UI panel's render target bound (panelWidth x panelHeight, cleared to transparent).
    void RenderFrame(float nearClip, float farClip, const Matrix4& worldToTracking,
                     const std::function<void(const Matrix4& viewMatrix, const Matrix4& projectionMatrix)>& renderView,
                     uint32_t panelWidth, uint32_t panelHeight, const std::function<void()>& renderPanel);

    // Controller state, as of the last rendered frame.
    struct Input
    {
        // Where the controller's pointer hits the UI panel, from bottom-left (0, 0) to top-right (1, 1).
        bool pointerOnPanel = false;
        Vector2 pointerPanelPosition;

        // Buttons, mapped to mouse/keyboard equivalents.
        bool primary = false;   // trigger: left click
        bool secondary = false; // B/Y: right click
        bool menu = false;      // menu: escape

        // Thumbstick, each axis in [-1, 1].
        Vector2 move;
    };
    const Input& GetInput();

    // The controller's pointer as a ray in world space. Returns false if the pointer isn't tracked or there's no 3D scene.
    bool GetPointerRay(Ray& ray);
}
