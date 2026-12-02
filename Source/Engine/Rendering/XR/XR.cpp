#include "XR.h"

#if defined(GENGINE_XR)

#include <cstring>
#include <vector>

#include <GL/glew.h>

#include "Log.h"
#include "Quaternion.h"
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

    struct Eye
    {
        XrSwapchain swapchain = XR_NULL_HANDLE;
        int32_t width = 0;
        int32_t height = 0;
        std::vector<XrSwapchainImageOpenGLKHR> images;
        GLuint depthBuffer = GL_NONE;
    };
    std::vector<XrViewConfigurationView> viewConfigs;
    std::vector<Eye> eyes;
    GLuint framebuffer = GL_NONE;

    // How many world units make up one meter. GK3 world units appear to be about an inch.
    float unitsPerMeter = 39.37f;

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

    Matrix4 PoseToEngine(const XrPosef& pose)
    {
        // OpenXR is right-handed (+Y up, -Z forward) and in meters.
        // Engine view space is left-handed (+Y up, +Z forward) and in world units. Mirroring Z converts between them.
        Vector3 position(pose.position.x, pose.position.y, -pose.position.z);
        Quaternion rotation(-pose.orientation.x, -pose.orientation.y, pose.orientation.z, pose.orientation.w);
        return Matrix4::MakeTranslate(position * unitsPerMeter) * Matrix4::MakeRotate(rotation);
    }

    void DestroySession()
    {
        for(Eye& eye : eyes)
        {
            if(eye.swapchain != XR_NULL_HANDLE) { xrDestroySwapchain(eye.swapchain); }
            if(eye.depthBuffer != GL_NONE) { glDeleteRenderbuffers(1, &eye.depthBuffer); }
        }
        eyes.clear();
        if(framebuffer != GL_NONE)
        {
            glDeleteFramebuffers(1, &framebuffer);
            framebuffer = GL_NONE;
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
        int64_t format = 0;
        for(int64_t preferred : { static_cast<int64_t>(GL_SRGB8_ALPHA8), static_cast<int64_t>(GL_RGBA8) })
        {
            for(int64_t available : formats)
            {
                if(available == preferred) { format = preferred; break; }
            }
            if(format != 0) { break; }
        }
        if(format == 0)
        {
            Logf("OpenXR: runtime offers no usable swapchain format.");
            return false;
        }

        // Create a swapchain (plus depth buffer) per eye.
        uint32_t viewCount = 0;
        xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &viewCount, nullptr);
        viewConfigs.assign(viewCount, { XR_TYPE_VIEW_CONFIGURATION_VIEW });
        xrEnumerateViewConfigurationViews(instance, systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount, viewConfigs.data());
        eyes.resize(viewCount);
        for(uint32_t i = 0; i < viewCount; ++i)
        {
            Eye& eye = eyes[i];
            eye.width = static_cast<int32_t>(viewConfigs[i].recommendedImageRectWidth);
            eye.height = static_cast<int32_t>(viewConfigs[i].recommendedImageRectHeight);

            XrSwapchainCreateInfo swapchainInfo { XR_TYPE_SWAPCHAIN_CREATE_INFO };
            swapchainInfo.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
            swapchainInfo.format = format;
            swapchainInfo.sampleCount = 1;
            swapchainInfo.width = static_cast<uint32_t>(eye.width);
            swapchainInfo.height = static_cast<uint32_t>(eye.height);
            swapchainInfo.faceCount = 1;
            swapchainInfo.arraySize = 1;
            swapchainInfo.mipCount = 1;
            if(!Check(xrCreateSwapchain(session, &swapchainInfo, &eye.swapchain), "xrCreateSwapchain")) { return false; }

            uint32_t imageCount = 0;
            xrEnumerateSwapchainImages(eye.swapchain, 0, &imageCount, nullptr);
            eye.images.assign(imageCount, { XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_KHR });
            xrEnumerateSwapchainImages(eye.swapchain, imageCount, &imageCount, reinterpret_cast<XrSwapchainImageBaseHeader*>(eye.images.data()));

            glGenRenderbuffers(1, &eye.depthBuffer);
            glBindRenderbuffer(GL_RENDERBUFFER, eye.depthBuffer);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, eye.width, eye.height);
        }
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glGenFramebuffers(1, &framebuffer);

        // Frames are paced by the headset. Also waiting for the desktop window's vsync would halve the frame rate.
        SDL_GL_SetSwapInterval(0);
        Logf("OpenXR: session created (%u views, %dx%d per eye).", viewCount, eyes.empty() ? 0 : eyes[0].width, eyes.empty() ? 0 : eyes[0].height);
        return true;
    }

    void PollEvents()
    {
        XrEventDataBuffer event { XR_TYPE_EVENT_DATA_BUFFER };
        while(xrPollEvent(instance, &event) == XR_SUCCESS)
        {
            if(event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED)
            {
                const XrEventDataSessionStateChanged& stateChanged = reinterpret_cast<const XrEventDataSessionStateChanged&>(event);
                sessionState = stateChanged.state;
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

void XR::RenderFrame(float nearClip, float farClip, const std::function<void(const Matrix4& eyeToCamera, const Matrix4& projection)>& renderView)
{
    XrFrameState frameState { XR_TYPE_FRAME_STATE };
    if(!Check(xrWaitFrame(session, nullptr, &frameState), "xrWaitFrame")) { return; }
    if(!Check(xrBeginFrame(session, nullptr), "xrBeginFrame")) { return; }

    std::vector<XrCompositionLayerProjectionView> projectionViews;
    XrCompositionLayerProjection layer { XR_TYPE_COMPOSITION_LAYER_PROJECTION };
    if(frameState.shouldRender)
    {
        std::vector<XrView> views(eyes.size(), { XR_TYPE_VIEW });
        XrViewLocateInfo locateInfo { XR_TYPE_VIEW_LOCATE_INFO };
        locateInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        locateInfo.displayTime = frameState.predictedDisplayTime;
        locateInfo.space = appSpace;
        XrViewState viewState { XR_TYPE_VIEW_STATE };
        uint32_t viewCount = 0;
        bool located = Check(xrLocateViews(session, &locateInfo, &viewState, static_cast<uint32_t>(views.size()), &viewCount, views.data()), "xrLocateViews");
        if(located && (viewState.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) != 0)
        {
            GLint windowViewport[4] = { 0 };
            glGetIntegerv(GL_VIEWPORT, windowViewport);
            glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
            projectionViews.resize(viewCount, { XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW });
            for(uint32_t i = 0; i < viewCount; ++i)
            {
                Eye& eye = eyes[i];
                uint32_t imageIndex = 0;
                xrAcquireSwapchainImage(eye.swapchain, nullptr, &imageIndex);
                XrSwapchainImageWaitInfo waitInfo { XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO };
                waitInfo.timeout = XR_INFINITE_DURATION;
                xrWaitSwapchainImage(eye.swapchain, &waitInfo);

                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, eye.images[imageIndex].image, 0);
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, eye.depthBuffer);
                glViewport(0, 0, eye.width, eye.height);
                glDepthMask(GL_TRUE);
                glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

                const XrFovf& fov = views[i].fov;
                Matrix4 projection = RenderTransforms::MakePerspective(Math::Tan(fov.angleLeft), Math::Tan(fov.angleRight),
                                                                       Math::Tan(fov.angleDown), Math::Tan(fov.angleUp), nearClip, farClip);
                renderView(PoseToEngine(views[i].pose), projection);

                XrSwapchainImageReleaseInfo releaseInfo { XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO };
                xrReleaseSwapchainImage(eye.swapchain, &releaseInfo);

                projectionViews[i].pose = views[i].pose;
                projectionViews[i].fov = views[i].fov;
                projectionViews[i].subImage.swapchain = eye.swapchain;
                projectionViews[i].subImage.imageRect.extent = { eye.width, eye.height };
            }

            // Back to the desktop window.
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(windowViewport[0], windowViewport[1], windowViewport[2], windowViewport[3]);

            layer.space = appSpace;
            layer.viewCount = viewCount;
            layer.views = projectionViews.data();
        }
    }

    const XrCompositionLayerBaseHeader* layers[] = { reinterpret_cast<XrCompositionLayerBaseHeader*>(&layer) };
    XrFrameEndInfo endInfo { XR_TYPE_FRAME_END_INFO };
    endInfo.displayTime = frameState.predictedDisplayTime;
    endInfo.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    endInfo.layerCount = projectionViews.empty() ? 0 : 1;
    endInfo.layers = layers;
    Check(xrEndFrame(session, &endInfo), "xrEndFrame");
}

#else

bool XR::Init() { return false; }
void XR::Shutdown() { }
bool XR::Active() { return false; }
void XR::RenderFrame(float, float, const std::function<void(const Matrix4&, const Matrix4&)>&) { }

#endif
