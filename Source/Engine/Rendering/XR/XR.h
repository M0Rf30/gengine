//
// Optional virtual reality output, implemented with OpenXR.
//
// When enabled (VR/Enabled pref) and a runtime is available, each frame the 3D scene
// is also rendered once per eye into the headset. The desktop window keeps working as normal.
//
// Only compiled when the build finds OpenXR (GENGINE_XR). Currently requires OpenGL via GLX (X11 or XWayland).
//
#pragma once
#include <functional>

#include "Matrix4.h"

namespace XR
{
    // Must be called after the graphics API is initialized (an OpenGL context must be current).
    // Returns false if VR is disabled, unsupported in this build, or no headset/runtime is available.
    bool Init();
    void Shutdown();

    // True if a headset session is running, so frames should be submitted to it.
    bool Active();

    // Renders one frame to the headset.
    // Calls "renderView" once per eye, with that eye's render target bound and cleared.
    // "eyeToCamera" transforms from eye space to camera space (engine handedness, world units).
    // "projection" is that eye's projection matrix, using the given near/far clip planes.
    void RenderFrame(float nearClip, float farClip, const std::function<void(const Matrix4& eyeToCamera, const Matrix4& projection)>& renderView);
}
