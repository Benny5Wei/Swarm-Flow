#include "CoreMinimal.h"
#include "Containers/Ticker.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Engine/World.h"
#include "UObject/Package.h"
#include "Framework/Application/SlateApplication.h"
#include "HAL/PlatformFile.h"
#include "ImageUtils.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Modules/ModuleManager.h"
#include "Serialization/JsonSerializer.h"
#include "Widgets/SWindow.h"

class FBrowserPicker : public IModuleInterface
{
    FString Directory;
    FTSTicker::FDelegateHandle Handle;
    double NextFrame = 0;
    double ReleaseTime = 0;
    FKey Held;
    bool MapPublished = false;

    void StartupModule() override
    {
        if (!FParse::Value(FCommandLine::Get(), TEXT("BrowserPickerDir="), Directory)) return;
        Handle = FTSTicker::GetCoreTicker().AddTicker(
            FTickerDelegate::CreateRaw(this, &FBrowserPicker::Tick), 0.03f);
        UE_LOG(LogTemp, Display, TEXT("BrowserPicker active in %s"), *Directory);
    }

    void ShutdownModule() override
    {
        FTSTicker::GetCoreTicker().RemoveTicker(Handle);
    }

    void PressKey(FSlateApplication& App, const FString& Name)
    {
        static const TMap<FString, FKey> Keys = {
            {TEXT("F2"), EKeys::F2}, {TEXT("Return"), EKeys::Enter},
            {TEXT("BackSpace"), EKeys::BackSpace}, {TEXT("space"), EKeys::SpaceBar},
            {TEXT("Left"), EKeys::Left}, {TEXT("Right"), EKeys::Right},
            {TEXT("Up"), EKeys::Up}, {TEXT("Down"), EKeys::Down}
        };
        static const FKey Digits[] = {
            EKeys::Zero, EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four,
            EKeys::Five, EKeys::Six, EKeys::Seven, EKeys::Eight, EKeys::Nine
        };
        FKey Key = Keys.FindRef(Name);
        if (Name.Len() == 1 && FChar::IsLower(Name[0])) Key = FKey(FName(*Name.ToUpper()));
        if (Name.Len() == 1 && FChar::IsDigit(Name[0])) Key = Digits[Name[0] - '0'];
        if (!Key.IsValid()) return;

        const TCHAR Character = Name.Len() == 1 ? Name[0] : (Key == EKeys::SpaceBar ? ' ' : 0);
        const FModifierKeysState Mods;
        if (!App.ProcessKeyDownEvent(FKeyEvent(Key, Mods, 0, false, Character, 0)) && Character)
            App.ProcessKeyCharEvent(FCharacterEvent(Character, Mods, 0, false));
        if (Name.Len() == 1 && FString(TEXT("wasdqe")).Contains(Name))
        {
            Held = Key;
            ReleaseTime = FPlatformTime::Seconds() + 0.15;
        }
        else App.ProcessKeyUpEvent(FKeyEvent(Key, Mods, 0, false, Character, 0));
    }

    void ProcessInput(FSlateApplication& App, SWindow& Window, const FJsonObject& Input)
    {
        FString Name;
        if (Input.TryGetStringField(TEXT("key"), Name))
        {
            PressKey(App, Name);
            return;
        }
        double X, Y;
        const bool Drag = Input.TryGetNumberField(TEXT("dx"), X) && Input.TryGetNumberField(TEXT("dy"), Y);
        if (!Drag && !(Input.TryGetNumberField(TEXT("x"), X) && Input.TryGetNumberField(TEXT("y"), Y))) return;
        const FVector2D Origin = Window.GetPositionInScreen();
        const FVector2D Size = Window.GetSizeInScreen();
        const FVector2D Start = Origin + Size * (Drag ? FVector2D(0.5, 0.5) : FVector2D(X, Y));
        const FVector2D End = Drag ? Start + FVector2D(X, Y) : Start;
        const FKey Button = Drag ? EKeys::RightMouseButton : EKeys::LeftMouseButton;
        const FModifierKeysState Mods;
        TSet<FKey> Pressed;
        Pressed.Add(Button);
        App.ProcessMouseButtonDownEvent(Window.GetNativeWindow(), FPointerEvent(0, Start, Start, Pressed, Button, 0, Mods));
        if (Drag) App.ProcessMouseMoveEvent(FPointerEvent(0, End, Start, Pressed, EKeys::Invalid, 0, Mods));
        Pressed.Reset();
        App.ProcessMouseButtonUpEvent(FPointerEvent(0, End, End, Pressed, Button, 0, Mods));
    }

    bool Tick(float)
    {
        if (!GEngine || !GEngine->GameViewport || !FSlateApplication::IsInitialized()) return true;
        if (!MapPublished)
        {
            const UWorld* World = GEngine->GameViewport->GetWorld();
            if (World && World->IsGameWorld() && World->HasBegunPlay())
            {
                const FString Map = World->GetOutermost()->GetName();
                const FString Stage = Directory / TEXT("map.tmp");
                if (Map.StartsWith(TEXT("/Game/")))
                {
                    MapPublished = FFileHelper::SaveStringToFile(Map, *Stage, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM)
                        && IPlatformFile::GetPlatformPhysical().MoveFile(*(Directory / TEXT("map.txt")), *Stage);
                }
            }
        }
        const TSharedPtr<SWindow> Window = GEngine->GameViewport->GetWindow();
        if (!Window) return true;
        auto& App = FSlateApplication::Get();
        auto& Files = IFileManager::Get();
        const double Now = FPlatformTime::Seconds();
        if (Held.IsValid() && Now >= ReleaseTime)
        {
            App.ProcessKeyUpEvent(FKeyEvent(Held, FModifierKeysState(), 0, false, 0, 0));
            Held = EKeys::Invalid;
        }
        const FString Request = Directory / TEXT("input.json");
        if (!Held.IsValid() && Files.FileExists(*Request))
        {
            FString Payload;
            TSharedPtr<FJsonObject> Input;
            if (FFileHelper::LoadFileToString(Payload, *Request) && Files.Delete(*Request)
                && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Payload), Input))
                ProcessInput(App, *Window, *Input);
        }

        const FString Refresh = Directory / TEXT("refresh");
        if (Now < NextFrame || !Files.FileExists(*Refresh)) return true;
        NextFrame = Now + 0.35;
        Files.Delete(*Refresh);
        TArray<FColor> Pixels;
        FIntVector Size;
        if (App.TakeScreenshot(Window.ToSharedRef(), Pixels, Size))
        {
            for (FColor& Pixel : Pixels) Pixel.A = 255;
            TArray64<uint8> Png;
            FImageUtils::PNGCompressImageArray(Size.X, Size.Y, Pixels, Png);
            const FString Stage = Directory / TEXT("frame.tmp");
            // On Linux the physical move replaces atomically. FileManager first unlinks the old frame.
            if (Png.IsEmpty() || !FFileHelper::SaveArrayToFile(Png, *Stage)
                || !IPlatformFile::GetPlatformPhysical().MoveFile(*(Directory / TEXT("frame.png")), *Stage))
                UE_LOG(LogTemp, Error, TEXT("BrowserPicker could not publish frame in %s"), *Directory);
        }
        return true;
    }
};

IMPLEMENT_MODULE(FBrowserPicker, BrowserPicker)
