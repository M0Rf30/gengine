#include "XR.h"

#if defined(GENGINE_XR)

#include <cstring>
#include <vector>

#include <GL/glew.h>

#include "Log.h"
#include "Quaternion.h"
#include "Ray.h"
#include "RenderTransforms.h"
#include "SaveManager.h"
#include "Vector3.h"

// X11/GLX headers define macros (None, Bool, Status, etc) that collide with engine code, so they come last.
#include <GL/glx.h>
#include <SDL.h>
#define XR_USE_PLATFORM_XLIB
#define XR_USE_GRAPHICS_API_OPENGL
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

// OpenXR structs are idiomatically initialized with just their type (e.g. { XR_TYPE_VIEW }); remaining members are zeroed.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

namespace
{
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId systemId = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace appSpace = XR_NULL_HANDLE;
    XrSessionState sessionState = XR_SESSION_STATE_UNKNOWN;
    bool sessionRunning = false;

    // A swapchain (set of images the runtime displays) plus our depth buffer for it.
    struct Swapchain
    {
        XrSwapchain swapchain = XR_NULL_HANDLE;
        int32_t width = 0;
        int32_t height = 0;
        std::vector<XrSwapchainImageOpenGLKHR> images;
        GLuint depthBuffer = GL_NONE;
    };
    int64_t swapchainFormat = 0;
    std::vector<Swapchain> eyes;
    Swapchain panel;
    GLuint framebuffer = GL_NONE;

    // Per-frame data, kept around to avoid reallocating every frame.
    std::vector<XrView> views;
    std::vector<XrCompositionLayerProjectionView> projectionViews;

    // How many world units make up one meter. GK3 world units appear to be about an inch.
    float unitsPerMeter = 39.37f;

    // The UI panel floats in front of the player's starting head position (meters, OpenXR tracking space).
    const float kPanelDistance = 1.5f;
    const float kPanelCenterY = -0.15f;
    const float kPanelWidth = 1.8f;
    float panelHeight = kPanelWidth * 9.0f / 16.0f;

    // Controller actions.
    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction aimAction = XR_NULL_HANDLE;
    XrAction primaryAction = XR_NULL_HANDLE;
    XrAction secondaryAction = XR_NULL_HANDLE;
    XrAction menuAction = XR_NULL_HANDLE;
    XrAction moveAction = XR_NULL_HANDLE;
    XrPath handPaths[2] = { XR_NULL_PATH, XR_NULL_PATH }; // left, right
    XrSpace aimSpaces[2] = { XR_NULL_HANDLE, XR_NULL_HANDLE };

    // The hand that last pulled its trigger is the one that points. Default to the right hand.
    int pointerHand = 1;
    bool primaryPressed[2] = { false, false };

    XR::Input input;
    bool pointerTracked = false;
    XrPosef pointerPose;

    // From tracking space (engine handedness, world units) to world space, as of the last rendered frame.
    Matrix4 trackingToWorld;
    bool hasWorld = false;

    bool Check(XrResult result, const char* what)
    {
        if(XR_SUCCEEDED(result)) { return true; }
        char resultString[XR_MAX_RESULT_STRING_SIZE] = { 0 };
        if(instance != XR_NULL_HANDLE)
        {
            xrResultToString(instance, result, resultString);
        }
        Logf("OpenXR: %s failed (%s / %d).", what, resultString, static_cast<int>(result));
        return false;
    }

    XrPath ToPath(const char* string)
    {
        XrPath path = XR_NULL_PATH;
        xrStringToPath(instance, string, &path);
        return path;
    }

    Matrix4 PoseToEngine(const XrPosef& pose)
    {
        // OpenXR is right-handed (+Y up, -Z forward) and in meters.
        // Engine view space is left-handed (+Y up, +Z forward) and in world units. Mirroring Z converts between them.
        Vector3 position(pose.position.x, pose.position.y, -pose.position.z);
        Quaternion rotation(-pose.orientation.x, -pose.orientation.y, pose.orientation.z, pose.orientation.w);
        return Matrix4::MakeTranslate(position * unitsPerMeter) * Matrix4::MakeRotate(rotation);
    }

    void ClearInput()
    {
        input = XR::Input();
        pointerTracked = false;
        primaryPressed[0] = primaryPressed[1] = false;
    }

    bool CreateSwapchain(Swapchain& target, int32_t width, int32_t height, bool withDepth)
    {
        target.width = width;
        target.height = height;

        XrSwapchainCreateInfo swapchainInfo { XR_TYPE_SWAPCHAIN_CREATE_INFO };
        swapchainInfo.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        swapchainInfo.format = swapchainFormat;
        swapchainInfo.sampleCount = 1;
        swapchainInfo.width = static_cast<uint32_t>(width);
        swapchainInfo.height = static_cast<uint32_t>(height);
        swapchainInfo.faceCount = 1;
        swapchainInfo.arraySize = 1;
        swapchainInfo.mipCount = 1;
        if(!Check(xrCreateSwapchain(session, &swapchainInfo, &target.swapchain), "xrCreateSwapchain")) { return false; }

        uint32_t imageCount = 0;
        xrEnumerateSwapchainImages(target.swapchain, 0, &imageCount, nullptr);
        target.images.assign(imageCount, { XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_KHR });
        xrEnumerateSwapchainImages(target.swapchain, imageCount, &imageCount, reinterpret_cast<XrSwapchainImageBaseHeader*>(target.images.data()));

        if(withDepth)
        {
            glGenRenderbuffers(1, &target.depthBuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, target.depthBuffer);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width, height);
            glBindRenderbuffer(GL_RENDERBUFFER, 0);
        }
        return true;
    }

    void DestroySwapchain(Swapchain& target)
    {
        if(target.swapchain != XR_NULL_HANDLE) { xrDestroySwapchain(target.swapchain); }
        if(target.depthBuffer != GL_NONE) { glDeleteRenderbuffers(1, &target.depthBuffer); }
        target = Swapchain();
    }

    // Acquires the next image of a swapchain and attaches it (and its depth buffer, if any) to our framebuffer.
    void BeginSwapchainImage(const Swapchain& target)
    {
        uint32_t imageIndex = 0;
        xrAcquireSwapchainImage(target.swapchain, nullptr, &imageIndex);
        XrSwapchainImageWaitInfo waitInfo { XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO };
        waitInfo.timeout = XR_INFINITE_DURATION;
        xrWaitSwapchainImage(target.swapchain, &waitInfo);

        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target.images[imageIndex].image, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, target.depthBuffer);
        glViewport(0, 0, target.width, target.height);
    }

    void EndSwapchainImage(const Swapchain& target)
    {
        XrSwapchainImageReleaseInfo releaseInfo { XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO };
        xrReleaseSwapchainImage(target.swapchain, &releaseInfo);
    }

    bool CreateAction(const char* name, const char* localizedName, XrActionType type, bool perHand, XrAction& action)
    {
        XrActionCreateInfo actionInfo { XR_TYPE_ACTION_CREATE_INFO };
        std::strncpy(actionInfo.actionName, name, XR_MAX_ACTION_NAME_SIZE - 1);
        std::strncpy(actionInfo.localizedActionName, localizedName, XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
        actionInfo.actionType = type;
        if(perHand)
        {
            actionInfo.countSubactionPaths = 2;
            actionInfo.subactionPaths = handPaths;
        }
        return Check(xrCreateAction(actionSet, &actionInfo, &action), "xrCreateAction");
    }

    void SuggestBindings(const char* profile, const std::vector<std::pair<XrAction, const char*>>& bindings)
    {
        std::vector<XrActionSuggestedBinding> suggested;
        for(const auto& binding : bindings)
        {
            suggested.push_back({ binding.first, ToPath(binding.second) });
        }
        XrInteractionProfileSuggestedBinding suggestedInfo { XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING };
        suggestedInfo.interactionProfile = ToPath(profile);
        suggestedInfo.countSuggestedBindings = static_cast<uint32_t>(suggested.size());
        suggestedInfo.suggestedBindings = suggested.data();
        Check(xrSuggestInteractionProfileBindings(instance, &suggestedInfo), profile);
    }

    bool CreateActions()
    {
        XrActionSetCreateInfo setInfo { XR_TYPE_ACTION_SET_CREATE_INFO };
        std::strncpy(setInfo.actionSetName, "gameplay", XR_MAX_ACTION_SET_NAME_SIZE - 1);
        std::strncpy(setInfo.localizedActionSetName, "Gameplay", XR_MAX_LOCALIZED_ACTION_SET_NAME_SIZE - 1);
        if(!Check(xrCreateActionSet(instance, &setInfo, &actionSet), "xrCreateActionSet")) { return false; }

        handPaths[0] = ToPath("/user/hand/left");
        handPaths[1] = ToPath("/user/hand/right");
        if(!CreateAction("aim", "Point", XR_ACTION_TYPE_POSE_INPUT, true, aimAction) ||
           !CreateAction("primary", "Click", XR_ACTION_TYPE_BOOLEAN_INPUT, true, primaryAction) ||
           !CreateAction("secondary", "Right Click", XR_ACTION_TYPE_BOOLEAN_INPUT, false, secondaryAction) ||
           !CreateAction("menu", "Menu", XR_ACTION_TYPE_BOOLEAN_INPUT, false, menuAction) ||
           !CreateAction("move", "Move Camera", XR_ACTION_TYPE_VECTOR2F_INPUT, false, moveAction))
        {
            return false;
        }

        // Quest (Touch) controllers. Runtimes also remap these for other controller types.
        SuggestBindings("/interaction_profiles/oculus/touch_controller", {
            { aimAction, "/user/hand/left/input/aim/pose" },
            { aimAction, "/user/hand/right/input/aim/pose" },
            { primaryAction, "/user/hand/left/input/trigger/value" },
            { primaryAction, "/user/hand/right/input/trigger/value" },
            { secondaryAction, "/user/hand/left/input/y/click" },
            { secondaryAction, "/user/hand/right/input/b/click" },
            { menuAction, "/user/hand/left/input/menu/click" },
            { moveAction, "/user/hand/left/input/thumbstick" },
            { moveAction, "/user/hand/right/input/thumbstick" }
        });

        // Fallback that every runtime supports.
        SuggestBindings("/interaction_profiles/khr/simple_controller", {
            { aimAction, "/user/hand/left/input/aim/pose" },
            { aimAction, "/user/hand/right/input/aim/pose" },
            { primaryAction, "/user/hand/left/input/select/click" },
            { primaryAction, "/user/hand/right/input/select/click" },
            { menuAction, "/user/hand/left/input/menu/click" },
            { menuAction, "/user/hand/right/input/menu/click" }
        });

        for(int hand = 0; hand < 2; ++hand)
        {
            XrActionSpaceCreateInfo spaceInfo { XR_TYPE_ACTION_SPACE_CREATE_INFO };
            spaceInfo.action = aimAction;
            spaceInfo.subactionPath = handPaths[hand];
            spaceInfo.poseInActionSpace.orientation.w = 1.0f;
            if(!Check(xrCreateActionSpace(session, &spaceInfo, &aimSpaces[hand]), "xrCreateActionSpace")) { return false; }
        }

        XrSessionActionSetsAttachInfo attachInfo { XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO };
        attachInfo.countActionSets = 1;
        attachInfo.actionSets = &actionSet;
        return Check(xrAttachSessionActionSets(session, &attachInfo), "xrAttachSessionActionSets");
    }

    bool GetBoolean(XrAction action, XrPath subactionPath)
    {
        XrActionStateGetInfo getInfo { XR_TYPE_ACTION_STATE_GET_INFO };
        getInfo.action = action;
        getInfo.subactionPath = subactionPath;
        XrActionStateBoolean state { XR_TYPE_ACTION_STATE_BOOLEAN };
        return XR_SUCCEEDED(xrGetActionStateBoolean(session, &getInfo, &state)) && state.isActive && state.currentState;
    }

    void UpdateInput(XrTime time)
    {
        // Input is only available while the app has focus (e.g. not while the headset's system menu is open).
        if(sessionState != XR_SESSION_STATE_FOCUSED)
        {
            ClearInput();
            return;
        }
        XrActiveActionSet activeSet { actionSet, XR_NULL_PATH };
        XrActionsSyncInfo syncInfo { XR_TYPE_ACTIONS_SYNC_INFO };
        syncInfo.countActiveActionSets = 1;
        syncInfo.activeActionSets = &activeSet;
        if(xrSyncActions(session, &syncInfo) != XR_SUCCESS)
        {
            ClearInput();
            return;
        }

        for(int hand = 0; hand < 2; ++hand)
        {
            bool pressed = GetBoolean(primaryAction, handPaths[hand]);
            if(pressed && !primaryPressed[hand])
            {
                pointerHand = hand;
            }
            primaryPressed[hand] = pressed;
        }
        input.primary = primaryPressed[0] || primaryPressed[1];
        input.secondary = GetBoolean(secondaryAction, XR_NULL_PATH);
        input.menu = GetBoolean(menuAction, XR_NULL_PATH);

        XrActionStateGetInfo getInfo { XR_TYPE_ACTION_STATE_GET_INFO };
        getInfo.action = moveAction;
        XrActionStateVector2f moveState { XR_TYPE_ACTION_STATE_VECTOR2F };
        bool moveActive = XR_SUCCEEDED(xrGetActionStateVector2f(session, &getInfo, &moveState)) && moveState.isActive;
        input.move = moveActive ? Vector2(moveState.currentState.x, moveState.currentState.y) : Vector2::Zero;

        // Find where the pointing hand's ray hits the UI panel. The panel faces +Z, centered at (0, kPanelCenterY, -kPanelDistance).
        XrSpaceLocation location { XR_TYPE_SPACE_LOCATION };
        const XrSpaceLocationFlags kValid = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT | XR_SPACE_LOCATION_POSITION_VALID_BIT;
        pointerTracked = XR_SUCCEEDED(xrLocateSpace(aimSpaces[pointerHand], appSpace, time, &location)) &&
                         (location.locationFlags & kValid) == kValid;
        input.pointerOnPanel = false;
        if(pointerTracked)
        {
            pointerPose = location.pose;
            Vector3 origin(pointerPose.position.x, pointerPose.position.y, pointerPose.position.z);
            Quaternion rotation(pointerPose.orientation.x, pointerPose.orientation.y, pointerPose.orientation.z, pointerPose.orientation.w);
            Vector3 direction = rotation.Rotate(Vector3(0.0f, 0.0f, -1.0f));
            if(direction.z < -0.001f)
            {
                float distance = (-kPanelDistance - origin.z) / direction.z;
                if(distance > 0.0f)
                {
                    Vector3 hit = origin + direction * distance;
                    input.pointerOnPanel = true;
                    input.pointerPanelPosition.x = Math::Clamp(hit.x / kPanelWidth + 0.5f, 0.0f, 1.0f);
                    input.pointerPanelPosition.y = Math::Clamp((hit.y - kPanelCenterY) / panelHeight + 0.5f, 0.0f, 1.0f);
                }
            }
        }
    }

    void DestroySession()
    {
        for(Swapchain& eye : eyes)
        {
            DestroySwapchain(eye);
        }
        eyes.clear();
        DestroySwapchain(panel);
        if(framebuffer != GL_NONE)
        {
            glDeleteFramebuffers(1, &framebuffer);
            framebuffer = GL_NONE;
        }
        for(XrSpace& aimSpace : aimSpaces)
        {
            if(aimSpace != XR_NULL_HANDLE)
            {
                xrDestroySpace(aimSpace);
                aimSpace = XR_NULL_HANDLE;
            }
        }
        if(actionSet != XR_NULL_HANDLE)
        {
            xrDestroyActionSet(actionSet); // also destroys its actions
            actionSet = XR_NULL_HANDLE;
        }
        if(appSpace != XR_NULL_HANDLE)
        {
            xrDestroySpace(appSpace);
            appSpace = XR_NULL_HANDLE;
        }
        if(session != XR_NULL_HANDLE)
        {
            xrDestroySession(session);
            session = XR_NULL_HANDLE;
        }
        sessionRunning = false;
        ClearInput();
    }

    bool CreateSession()
    {
        // OpenXR requires querying graphics requirements before creating a session.
        PFN_xrGetOpenGLGraphicsRequirementsKHR getRequirements = nullptr;
        if(!Check(xrGetInstanceProcAddr(instance, "xrGetOpenGLGraphicsRequirementsKHR", reinterpret_cast<PFN_xrVoidFunction*>(&getRequirements)), "xrGetInstanceProcAddr")) { return false; }
        XrGraphicsRequirementsOpenGLKHR requirements { XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_KHR };
        if(!Check(getRequirements(instance, systemId, &requirements), "xrGetOpenGLGraphicsRequirementsKHR")) { return false; }

        // The runtime renders with our GL context, which SDL created with GLX.
        Display* display = glXGetCurrentDisplay();
        GLXContext context = glXGetCurrentContext();
        GLXDrawable drawable = glXGetCurrentDrawable();
        if(display == nullptr || context == nullptr)
        {
            Logf("OpenXR: no current GLX context. VR currently requires X11 (on Wayland, run with SDL_VIDEODRIVER=x11).");
            return false;
        }
        int fbConfigId = 0;
        glXQueryContext(display, context, GLX_FBCONFIG_ID, &fbConfigId);
        int fbConfigAttribs[] = { GLX_FBCONFIG_ID, fbConfigId, 0 };
        int fbConfigCount = 0;
        GLXFBConfig* fbConfigs = glXChooseFBConfig(display, DefaultScreen(display), fbConfigAttribs, &fbConfigCount);
        XrGraphicsBindingOpenGLXlibKHR binding { XR_TYPE_GRAPHICS_BINDING_OPENGL_XLIB_KHR };
        binding.xDisplay = display;
        binding.glxFBConfig = fbConfigCount > 0 ? fbConfigs[0] : nullptr;
        binding.glxDrawable = drawable;
        binding.glxContext = context;
        if(fbConfigCount > 0)
        {
            XVisualInfo* visual = glXGetVisualFromFBConfig(display, fbConfigs[0]);
            if(visual != nullptr)
            {
                binding.visualid = static_cast<uint32_t>(visual->visualid);
                XFree(visual);
            }
        }
        if(fbConfigs != nullptr) { XFree(fbConfigs); }

        XrSessionCreateInfo sessionInfo { XR_TYPE_SESSION_CREATE_INFO };
        sessionInfo.next = &binding;
        sessionInfo.systemId = systemId;
        if(!Check(xrCreateSession(instance, &sessionInfo, &session), "xrCreateSession")) { return false; }

        // Seated experience: LOCAL space has its origin at the head's position when the app started (or was recentered).
        XrReferenceSpaceCreateInfo spaceInfo { XR_TYPE_REFERENCE_SPACE_CREATE_INFO };
        spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
        spaceInfo.poseInReferenceSpace.orientation.w = 1.0f;
        if(!Check(xrCreateReferenceSpace(session, &spaceInfo, &appSpace), "xrCreateReferenceSpace")) { return false; }

        // Pick a swapchain format. The game renders gamma-space colors without sRGB conversion.
        // Writing those into an sRGB swapchain (with GL_FRAMEBUFFER_SRGB off) makes the runtime display them as intended.
        uint32_t formatCount = 0;
        xrEnumerateSwapchainFormats(session, 0, &formatCount, nullptr);
        std::vector<int64_t> formats(formatCount);
        xrEnumerateSwapchainFormats(session, formatCount, &formatCount, formats.data());
        swapchainFormat = 0;
        for(int64_t preferred : { static_cast<int64_t>(GL_SRGB8_ALPHA8), static_cast<int64_t>(GL_RGBA8) })
        {
            for(int64_t available : formats)
            {
                if(available == preferred) { swapchainFormat = preferred; break; }
            }
            if(swapchainFormat != 0) { break; }
        }
        if(swapchainFormat == 0)
        {
            Logf("OpenXR: runtime offers no usable swapchain format.");
            return false;
        }

        // Create a swapchain (plus depth buffer) per eye. The UI panel's swapchain is created on first use, once its size is known.
        uint32_t viewCount = 0;
        xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &viewCount, nullptr);
        std::vector<XrViewConfigurationView> viewConfigs(viewCount, { XR_TYPE_VIEW_CONFIGURATION_VIEW });
        xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount, viewConfigs.data());
        eyes.resize(viewCount);
        for(uint32_t i = 0; i < viewCount; ++i)
        {
            if(!CreateSwapchain(eyes[i], static_cast<int32_t>(viewConfigs[i].recommendedImageRectWidth),
                                static_cast<int32_t>(viewConfigs[i].recommendedImageRectHeight), true))
            {
                return false;
            }
        }
        views.assign(viewCount, { XR_TYPE_VIEW });
        projectionViews.assign(viewCount, { XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW });
        glGenFramebuffers(1, &framebuffer);

        if(!CreateActions()) { return false; }

        // Frames are paced by the headset. Also waiting for the desktop window's vsync would halve the frame rate.
        SDL_GL_SetSwapInterval(0);
        Logf("OpenXR: session created (%u views, %dx%d per eye).", viewCount, eyes.empty() ? 0 : eyes[0].width, eyes.empty() ? 0 : eyes[0].height);
        return true;
    }

    void PollEvents()
    {
        XrEventDataBuffer event { XR_TYPE_EVENT_DATA_BUFFER };
        while(session != XR_NULL_HANDLE && xrPollEvent(instance, &event) == XR_SUCCESS)
        {
            if(event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED)
            {
                const XrEventDataSessionStateChanged& stateChanged = reinterpret_cast<const XrEventDataSessionStateChanged&>(event);
                sessionState = stateChanged.state;
                if(sessionState != XR_SESSION_STATE_FOCUSED)
                {
                    ClearInput();
                }

                if(sessionState == XR_SESSION_STATE_READY)
                {
                    XrSessionBeginInfo beginInfo { XR_TYPE_SESSION_BEGIN_INFO };
                    beginInfo.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    sessionRunning = Check(xrBeginSession(session, &beginInfo), "xrBeginSession");
                }
                else if(sessionState == XR_SESSION_STATE_STOPPING)
                {
                    xrEndSession(session);
                    sessionRunning = false;
                }
                else if(sessionState == XR_SESSION_STATE_EXITING || sessionState == XR_SESSION_STATE_LOSS_PENDING)
                {
                    // Headset went away (or the runtime asked us to quit VR). Keep playing on the desktop.
                    Logf("OpenXR: session ended by runtime.");
                    DestroySession();
                }
            }
            else if(event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING)
            {
                Logf("OpenXR: runtime is going away.");
                DestroySession();
            }
            event = { XR_TYPE_EVENT_DATA_BUFFER };
        }
    }
}

bool XR::Init()
{
    if(!gSaveManager.GetPrefs()->GetBool(PREFS_VR, PREF_VR_ENABLED, false)) { return false; }
    unitsPerMeter = gSaveManager.GetPrefs()->GetFloat(PREFS_VR, PREF_VR_WORLD_UNITS_PER_METER, unitsPerMeter);

    const char* extensions[] = { XR_KHR_OPENGL_ENABLE_EXTENSION_NAME };
    XrInstanceCreateInfo instanceInfo { XR_TYPE_INSTANCE_CREATE_INFO };
    std::strncpy(instanceInfo.applicationInfo.applicationName, "Gabriel Knight 3", XR_MAX_APPLICATION_NAME_SIZE - 1);
    std::strncpy(instanceInfo.applicationInfo.engineName, "G-Engine", XR_MAX_ENGINE_NAME_SIZE - 1);
    instanceInfo.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    instanceInfo.enabledExtensionCount = 1;
    instanceInfo.enabledExtensionNames = extensions;
    if(!Check(xrCreateInstance(&instanceInfo, &instance), "xrCreateInstance"))
    {
        instance = XR_NULL_HANDLE;
        return false;
    }

    XrSystemGetInfo systemInfo { XR_TYPE_SYSTEM_GET_INFO };
    systemInfo.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if(!Check(xrGetSystem(instance, &systemInfo, &systemId), "xrGetSystem (is a headset connected?)") || !CreateSession())
    {
        Shutdown();
        return false;
    }
    return true;
}

void XR::Shutdown()
{
    DestroySession();
    if(instance != XR_NULL_HANDLE)
    {
        xrDestroyInstance(instance);
        instance = XR_NULL_HANDLE;
    }
}

bool XR::Active()
{
    if(session == XR_NULL_HANDLE) { return false; }

    // Keep processing events even while not running, so we notice when the headset becomes ready.
    PollEvents();
    return sessionRunning;
}

void XR::RenderFrame(float nearClip, float farClip, const Matrix4& worldToTracking,
                     const std::function<void(const Matrix4& viewMatrix, const Matrix4& projectionMatrix)>& renderView,
                     uint32_t panelWidth, uint32_t panelHeight, const std::function<void()>& renderPanel)
{
    XrFrameState frameState { XR_TYPE_FRAME_STATE };
    if(!Check(xrWaitFrame(session, nullptr, &frameState), "xrWaitFrame")) { return; }
    if(!Check(xrBeginFrame(session, nullptr), "xrBeginFrame")) { return; }

    UpdateInput(frameState.predictedDisplayTime);
    trackingToWorld = Matrix4::InverseTransform(worldToTracking);
    hasWorld = static_cast<bool>(renderView);

    XrCompositionLayerProjection projectionLayer { XR_TYPE_COMPOSITION_LAYER_PROJECTION };
    XrCompositionLayerQuad panelLayer { XR_TYPE_COMPOSITION_LAYER_QUAD };
    const XrCompositionLayerBaseHeader* layers[2] = { nullptr, nullptr };
    uint32_t layerCount = 0;
    if(frameState.shouldRender)
    {
        GLint windowViewport[4] = { 0 };
        glGetIntegerv(GL_VIEWPORT, windowViewport);
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);

        // 3D scene, once per eye.
        XrViewLocateInfo locateInfo { XR_TYPE_VIEW_LOCATE_INFO };
        locateInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        locateInfo.displayTime = frameState.predictedDisplayTime;
        locateInfo.space = appSpace;
        XrViewState viewState { XR_TYPE_VIEW_STATE };
        uint32_t viewCount = 0;
        bool located = Check(xrLocateViews(session, &locateInfo, &viewState, static_cast<uint32_t>(views.size()), &viewCount, views.data()), "xrLocateViews");
        if(located && (viewState.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) != 0)
        {
            for(uint32_t i = 0; i < viewCount; ++i)
            {
                const Swapchain& eye = eyes[i];
                BeginSwapchainImage(eye);
                glDepthMask(GL_TRUE);
                glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                if(renderView)
                {
                    const XrFovf& fov = views[i].fov;
                    Matrix4 projection = RenderTransforms::MakePerspective(Math::Tan(fov.angleLeft), Math::Tan(fov.angleRight),
                                                                           Math::Tan(fov.angleDown), Math::Tan(fov.angleUp), nearClip, farClip);
                    renderView(Matrix4::InverseTransform(PoseToEngine(views[i].pose)) * worldToTracking, projection);
                }
                EndSwapchainImage(eye);

                projectionViews[i].pose = views[i].pose;
                projectionViews[i].fov = views[i].fov;
                projectionViews[i].subImage.swapchain = eye.swapchain;
                projectionViews[i].subImage.imageRect.extent = { eye.width, eye.height };
            }
            projectionLayer.space = appSpace;
            projectionLayer.viewCount = viewCount;
            projectionLayer.views = projectionViews.data();
            layers[layerCount++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&projectionLayer);
        }

        // UI panel, matching the window's size so the UI lays out and scissors exactly as on the desktop.
        if(panelWidth > 0 && panelHeight > 0)
        {
            int32_t width = static_cast<int32_t>(panelWidth);
            int32_t height = static_cast<int32_t>(panelHeight);
            if(panel.width != width || panel.height != height)
            {
                DestroySwapchain(panel);
                CreateSwapchain(panel, width, height, false);
            }
            if(panel.swapchain != XR_NULL_HANDLE)
            {
                BeginSwapchainImage(panel);
                glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                glClear(GL_COLOR_BUFFER_BIT);
                renderPanel();
                EndSwapchainImage(panel);

                panelHeight = kPanelWidth * static_cast<float>(height) / static_cast<float>(width);
                panelLayer.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                panelLayer.space = appSpace;
                panelLayer.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                panelLayer.subImage.swapchain = panel.swapchain;
                panelLayer.subImage.imageRect.extent = { width, height };
                panelLayer.pose.orientation.w = 1.0f;
                panelLayer.pose.position = { 0.0f, kPanelCenterY, -kPanelDistance };
                panelLayer.size = { kPanelWidth, panelHeight };
                layers[layerCount++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&panelLayer);
            }
        }

        // Back to the desktop window.
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(windowViewport[0], windowViewport[1], windowViewport[2], windowViewport[3]);
    }

    XrFrameEndInfo endInfo { XR_TYPE_FRAME_END_INFO };
    endInfo.displayTime = frameState.predictedDisplayTime;
    endInfo.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    endInfo.layerCount = layerCount;
    endInfo.layers = layers;
    Check(xrEndFrame(session, &endInfo), "xrEndFrame");
}

const XR::Input& XR::GetInput()
{
    return input;
}

bool XR::GetPointerRay(Ray& ray)
{
    if(!pointerTracked || !hasWorld) { return false; }
    Matrix4 pointerToWorld = trackingToWorld * PoseToEngine(pointerPose);
    ray = Ray(pointerToWorld.TransformPoint(Vector3::Zero), pointerToWorld.TransformVector(Vector3::UnitZ).Normalize());
    return true;
}

#else

namespace
{
    XR::Input input;
}

bool XR::Init() { return false; }
void XR::Shutdown() { }
bool XR::Active() { return false; }
void XR::RenderFrame(float, float, const Matrix4&, const std::function<void(const Matrix4&, const Matrix4&)>&, uint32_t, uint32_t, const std::function<void()>&) { }
const XR::Input& XR::GetInput() { return input; }
bool XR::GetPointerRay(Ray&) { return false; }

#endif
