#include "CoreMinimal.h"
#include "SelectionIdentityPolicy.h"
#include "Modules/ModuleManager.h"
#include "Containers/Ticker.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/Guid.h"
#include "HAL/FileManager.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/Pawn.h"
#include "Camera/PlayerCameraManager.h"
#include "Kismet/GameplayStatics.h"
#include "Components/PrimitiveComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/WorldPartitionStreamingSourceComponent.h"
#include "Components/SceneComponent.h"
#include "WorldPartition/WorldPartitionSubsystem.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshActor.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/BodyInstance.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "MeshDescriptionBuilder.h"
#include "StaticMeshAttributes.h"
#include "DrawDebugHelpers.h"
#include "Framework/Application/SlateApplication.h"
#include "Framework/Application/IInputProcessor.h"
#include "Widgets/SViewport.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "SimMode/SimModeBase.h"
#include "NedTransform.h"
#include "MassEntitySubsystem.h"
#include "MassEntityManager.h"
#include "MassEntityQuery.h"
#include "MassExecutionContext.h"
#include "Mass/EntityFragments.h"
#include "HAL/IConsoleManager.h"
#include "UObject/UnrealType.h"
#include "Misc/App.h"

DEFINE_LOG_CATEGORY_STATIC(LogManualSelection, Log, All);

namespace
{
using FObject = TSharedPtr<FJsonObject>;
using FValues = TArray<TSharedPtr<FJsonValue>>;
FValues VectorJson(const FVector& V)
{
    return {MakeShared<FJsonValueNumber>(V.X), MakeShared<FJsonValueNumber>(V.Y), MakeShared<FJsonValueNumber>(V.Z)};
}
FObject Object() { return MakeShared<FJsonObject>(); }
void SetVector(const FObject& O, const TCHAR* Key, const FVector& V) { O->SetArrayField(Key, VectorJson(V)); }
bool Finite(const FVector& V) { return !V.ContainsNaN() && FMath::IsFinite(V.X) && FMath::IsFinite(V.Y) && FMath::IsFinite(V.Z); }
bool ReadVector(const FObject& O, const TCHAR* Key, FVector& Out)
{
    const FValues* Values = nullptr;
    if (!O.IsValid() || !O->TryGetArrayField(Key, Values) || Values->Num() != 3) return false;
    for (const auto& Value : *Values) if (!Value.IsValid() || Value->Type != EJson::Number) return false;
    Out = FVector((*Values)[0]->AsNumber(), (*Values)[1]->AsNumber(), (*Values)[2]->AsNumber());
    return Finite(Out);
}
bool ReadObjectFile(const FString& Path, FObject& Out, int64 MaximumBytes = 8 * 1024 * 1024)
{
    if (IFileManager::Get().FileSize(*Path) > MaximumBytes) return false;
    FString Text;
    return FFileHelper::LoadFileToString(Text, *Path) &&
        FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Out);
}
bool WriteObjectFile(const FString& Path, const FObject& Value)
{
    FString Text;
    if (!FJsonSerializer::Serialize(Value.ToSharedRef(), TJsonWriterFactory<>::Create(&Text))) return false;
    const FString Temporary = Path + TEXT(".tmp");
    return FFileHelper::SaveStringToFile(Text, *Temporary, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) &&
        IFileManager::Get().Move(*Path, *Temporary, true, true, false, true);
}

#include "ScenePopulation.inl"
#include "HarborBoats.inl"
#include "SiteLandmarkProbe.inl"

// The offscreen collector has no moving picker observer. Keep its authored
// mission region activated independently of the player camera, including while
// AirSim is paused. This actor has no geometry and never moves the aircraft.
class FCaptureStreaming
{
    FObject Request, ActualFrame;
    FString Nonce, Output, LastSiteProbe;
    TWeakObjectPtr<ASimModeBase> Sim;
    FVector Center;
    double Radius = 0., LastWrite = 0.;
    int32 CompleteFrames = 0;
    TWeakObjectPtr<UWorld> World;
    TWeakObjectPtr<AActor> Actor;
    TWeakObjectPtr<UWorldPartitionStreamingSourceComponent> Source;
public:
    bool Read(const FString& Path)
    {
        FString Schema;
        return ReadObjectFile(Path,Request) &&
            Request->TryGetStringField(TEXT("schema"),Schema) && Schema == TEXT("capture-region-streaming-v1") &&
            Request->TryGetStringField(TEXT("nonce"),Nonce) && !Nonce.IsEmpty() &&
            Request->TryGetStringField(TEXT("result_path"),Output) && !FPaths::IsRelative(Output) &&
            ReadVector(Request,TEXT("center_world_ned_m"),Center) &&
            Request->TryGetNumberField(TEXT("radius_m"),Radius) && FMath::IsFinite(Radius) && Radius >= 30. && Radius <= 400.;
    }
    bool Update(float)
    {
        if (!Source.IsValid() && GEngine)
        {
            for (const FWorldContext& Context : GEngine->GetWorldContexts())
            {
                UWorld* W = Context.World();
                if (!W || !W->IsGameWorld() || !W->HasBegunPlay()) continue;
                for (TActorIterator<ASimModeBase> It(W); It; ++It)
                {
                    if (!It->HasActorBegunPlay() || !It->getApiProvider() || !It->isApiServerStarted()) continue;
                    World = W; Sim = *It;
                    FActorSpawnParameters Params;
                    Params.Name = TEXT("CaptureRegionStreaming");
                    Params.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
                    const auto& Transform = It->getGlobalNedTransform();
                    ActualFrame = Object();
                    SetVector(ActualFrame,TEXT("origin_ue_cm"),Transform.getGlobalOffset());
                    ActualFrame->SetNumberField(TEXT("world_to_meters"),Transform.fromNed(1.f));
                    Actor = W->SpawnActor<AActor>(AActor::StaticClass(),
                        Transform.fromGlobalNed(NedTransform::Vector3r(Center.X,Center.Y,Center.Z)),FRotator::ZeroRotator,Params);
                    if (!Actor.IsValid()) return true;
                    auto* Root = NewObject<USceneComponent>(Actor.Get());
                    Actor->AddInstanceComponent(Root); Actor->SetRootComponent(Root); Root->RegisterComponent();
                    Actor->SetActorLocation(Transform.fromGlobalNed(NedTransform::Vector3r(Center.X,Center.Y,Center.Z)));
                    Source = NewObject<UWorldPartitionStreamingSourceComponent>(Actor.Get());
                    Actor->AddInstanceComponent(Source.Get()); Source->RegisterComponent();
                    Source->TargetState = EStreamingSourceTargetState::Activated;
                    FStreamingSourceShape Shape; Shape.bUseGridLoadingRange = false;
                    Shape.Radius = Radius * Transform.fromNed(1.f);
                    Source->Shapes = {Shape}; Source->EnableStreamingSource();
                    break;
                }
                if (Source.IsValid()) break;
            }
        }
        if (!Source.IsValid() || !World.IsValid()) return true;
        if (auto* Partition = World->GetSubsystem<UWorldPartitionSubsystem>()) Partition->OnUpdateStreamingState();
        World->UpdateLevelStreaming();
        CompleteFrames = Source->IsStreamingCompleted() ? FMath::Min(CompleteFrames+1,1000) : 0;
        if (FPlatformTime::Seconds()-LastWrite >= .25)
        {
            // Only a site-owned streaming session accepts these two read-only queries.
            if (CompleteFrames>=3 && Request->HasField(TEXT("site_ref")) && Sim.IsValid() && Sim->isPaused())
            {
                const FString Dir=FPaths::GetPath(Output); FObject Probe; FString Owner, Id, Mode;
                if (ReadObjectFile(FPaths::Combine(Dir,TEXT("type2-probe.json")),Probe,65536) &&
                    Probe->TryGetStringField(TEXT("stream_nonce"),Owner) && Owner==Nonce && Probe->TryGetStringField(TEXT("nonce"),Id) &&
                    Id.Len()==32 && Id!=LastSiteProbe && Probe->TryGetStringField(TEXT("mode"),Mode))
                {
                    LastSiteProbe=Id; auto Reply=Object(); Reply->SetStringField(TEXT("schema"),Mode==TEXT("rotation_route")?TEXT("site-rotation-probe-v1"):TEXT("site-type2-probe-v1"));
                    Reply->SetStringField(TEXT("nonce"),Id); Reply->SetStringField(TEXT("stream_nonce"),Owner); Reply->SetStringField(TEXT("mode"),Mode);
                    Reply->SetBoolField(TEXT("measured"),MeasureSiteTask(Sim.Get(),Probe,Reply,Center,Radius));
                    WriteObjectFile(FPaths::Combine(Dir,TEXT("type2-response.json")),Reply);
                }
            }
            auto R = Object(); R->SetStringField(TEXT("schema"),TEXT("capture-region-streaming-v1"));
            R->SetStringField(TEXT("nonce"),Nonce);
            SetVector(ActualFrame,TEXT("world_origin_location_ue"),FVector(World->OriginLocation));
            R->SetObjectField(TEXT("coordinate_frame"),ActualFrame);
            R->SetBoolField(TEXT("streaming_complete"),CompleteFrames >= 3);
            R->SetNumberField(TEXT("complete_frames"),CompleteFrames);
            R->SetNumberField(TEXT("radius_m"),Radius); SetVector(R,TEXT("center_world_ned_m"),Center);
            R->SetNumberField(TEXT("updated_at_unix_s"),FDateTime::UtcNow().ToUnixTimestamp());
            R->SetBoolField(TEXT("flight_verified"),false);
            WriteObjectFile(Output,R); LastWrite = FPlatformTime::Seconds();
        }
        return true;
    }
    void Cleanup() { if (Actor.IsValid()) Actor->Destroy(); Source.Reset(); Actor.Reset(); }
};

class FSelection : public IInputProcessor, public TSharedFromThis<FSelection>
{
public:
    FObject Request, Result, SpawnHit, LandmarkHit, ApproachHit, Geometry, InstanceBounds, Preflight;
    FObject InitialSelection, PendingGeometry, RoutePreview;
    FValues SurfaceSamples;
    static constexpr const TCHAR* DefaultLandmarkName = TEXT("selected surface region");
    FString Session, Scene, Output, ReadyPath, Formation = TEXT("triangle"), Name = DefaultLandmarkName;
    FString Message = TEXT("请先选择出生位置。"), State = TEXT("editing");
    int32 Count = 3, Revision = 0, Tool = 1;
    TOptional<double> ApproachYawOverride;
    double Height = 3., Heading = 90., LastWrite = 0.;
    FVector SpawnSurface, SpawnCenterNed = FVector::ZeroVector, LandmarkPoint, ApproachSurface, CameraPos;
    FRotator CameraRotation;
    TWeakObjectPtr<UWorld> World;
    TWeakObjectPtr<ASimModeBase> SimMode;
    TWeakObjectPtr<APlayerController> Controller;
    TWeakObjectPtr<ACameraActor> Camera;
    TWeakObjectPtr<AActor> OldView;
    TWeakObjectPtr<UWorldPartitionStreamingSourceComponent> Streaming;
    TSharedPtr<SWidget> Hud, Panel;
    TSharedPtr<SEditableTextBox> NameBox;
    TSet<FKey> Held;
    bool Active = false, Dragging = false, Dirty = false, Finished = false;
    bool SiteMode = false, SiteScaleTest = false;
    FString SiteBudgetText;
    int32 AppliedNameRevision = INDEX_NONE;
    bool OldCursor = false, SavePending = false;
    FString SaveNonce;
    struct FSaveVariant { FString Formation; int32 Count; };
    const TArray<FSaveVariant> Variants = {{TEXT("triangle"),3}, {TEXT("v"),3}, {TEXT("v"),4}, {TEXT("v"),5},
        {TEXT("circle"),3}, {TEXT("circle"),4}, {TEXT("circle"),5}};
    TSet<int32> CheckedVariants;
    TArray<FSaveVariant> SaveQueue;
    TArray<FString> SaveFailures;
    int32 SaveIndex = 0, SavedCount = 0;
    bool ExitAfterSave = false, NextLandmarkAfterSave = false;
    FString SavedSummary = TEXT("本次已保存 0 个配置");
    FString Reuse, GeometryRequestPath, GeometryResponsePath, RoutePreviewPath, PreviewTriggerPath;
    FString LastGeometryNonce, PreviewMessage, LastValidationNonce;
    FValues GeometryRows;
    int32 GeometryIndex = 0, GeometryRevision = -1;
    double GeometryStarted = 0., LastBridgePoll = 0.;
    TWeakObjectPtr<AActor> PreviewStreamingActor;
    TWeakObjectPtr<UWorldPartitionStreamingSourceComponent> PreviewStreaming;
    FBox PreviewBounds = FBox(ForceInit);

    bool Read(const FString& File)
    {
        FString Text;
        if (!FFileHelper::LoadFileToString(Text, *File) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Request)) return false;
        FString Schema;
        if (!Request->TryGetStringField(TEXT("schema"), Schema) || Schema != TEXT("manual-selection-ue-request-v1") ||
            !Request->TryGetStringField(TEXT("session_id"), Session) || Session.IsEmpty() ||
            !Request->TryGetStringField(TEXT("scene_id"), Scene) ||
            !Request->TryGetStringField(TEXT("output_path"), Output) || FPaths::IsRelative(Output) ||
            !Request->TryGetStringField(TEXT("ready_path"), ReadyPath) || ReadyPath.IsEmpty() || FPaths::IsRelative(ReadyPath)) return false;
        FString Mode;
        if (Request->TryGetStringField(TEXT("mode"), Mode))
        {
            if (Mode != TEXT("site_auto")) return false;
            SiteMode = true; Tool = 2;
            const FObject* Opt = nullptr; FString Regime;
            if (!Request->TryGetObjectField(TEXT("site_options"),Opt) || !(*Opt)->TryGetStringField(TEXT("size_regime"),Regime) ||
                (Regime!=TEXT("standard") && Regime!=TEXT("scale_test"))) return false;
            SiteScaleTest = Regime==TEXT("scale_test");
            if ((*Opt)->HasTypedField<EJson::Null>(TEXT("limit")))
                SiteBudgetText = TEXT("全部可用组合");
            else
            {
                double Limit;
                if (!(*Opt)->HasTypedField<EJson::Number>(TEXT("limit")) || !(*Opt)->TryGetNumberField(TEXT("limit"),Limit) ||
                    !FMath::IsFinite(Limit) || Limit < 1 || Limit != FMath::FloorToDouble(Limit)) return false;
                SiteBudgetText = FString::Printf(TEXT("最多 %.0f 次"), Limit);
            }
        }
        Request->TryGetStringField(TEXT("formation"), Formation);
        double Number;
        if (Request->TryGetNumberField(TEXT("drone_count"), Number)) Count = static_cast<int32>(Number);
        Request->TryGetNumberField(TEXT("height_m"), Height);
        Request->TryGetNumberField(TEXT("heading_degrees"), Heading);
        if (Count < 3 || Count > 5 || (Formation != TEXT("triangle") && Formation != TEXT("v") && Formation != TEXT("circle")) ||
            (Formation == TEXT("triangle") && Count != 3) || !FMath::IsFinite(Height) || Height < 2. || Height > 30. ||
            !FMath::IsFinite(Heading) || Heading < -180. || Heading > 180.) return false;
        const FString Directory = FPaths::GetPath(Output);
        GeometryRequestPath = FPaths::Combine(Directory, TEXT("geometry-request.json"));
        GeometryResponsePath = FPaths::Combine(Directory, TEXT("geometry-response.json"));
        RoutePreviewPath = FPaths::Combine(Directory, TEXT("route-preview.json"));
        PreviewTriggerPath = FPaths::Combine(Directory, TEXT("preview-trigger.json"));
        const FObject* Initial = nullptr;
        if (Request->TryGetObjectField(TEXT("initial_selection"), Initial)) InitialSelection = *Initial;
        Request->TryGetStringField(TEXT("reuse"), Reuse);
        if (InitialSelection.IsValid() && Reuse != TEXT("spawn") && Reuse != TEXT("all")) return false;
        return true;
    }

    FVector Ned(const FVector& P) const
    {
        const auto N = SimMode->getGlobalNedTransform().toGlobalNed(P);
        return FVector(N.x(), N.y(), N.z());
    }
    FVector Ue(const FVector& P) const
    {
        return SimMode->getGlobalNedTransform().fromGlobalNed(NedTransform::Vector3r(P.X, P.Y, P.Z));
    }
    double Scale() const { return SimMode->getGlobalNedTransform().fromNed(1.f); }
    FVector Center() const { return SpawnCenterNed; }
    FCollisionQueryParams Params(bool Complex = true) const
    {
        FCollisionQueryParams P(SCENE_QUERY_STAT(ManualSelection), Complex);
        P.bReturnFaceIndex = true;
        if (Camera.IsValid()) P.AddIgnoredActor(Camera.Get());
        // The temporary observation fleet is not the requested new fleet.
        for (TActorIterator<AActor> It(World.Get()); It; ++It)
            if (It->GetName().StartsWith(TEXT("Drone"))) P.AddIgnoredActor(*It);
        return P;
    }
    // Big_City has one invisible, level-wide safety floor. It remains a
    // physical surface. Exempt only this component from optical queries and
    // only while it is not rendered (never ignore pooled FastGeo actors).
    void OpticalParams(FCollisionQueryParams& Q) const
    {
        SiteOpticalParams(World.Get(),Q);
    }
    bool Trace(const FVector& Start, const FVector& End, FHitResult& Hit, bool Optical = false) const
    {
        auto Query = Params();
        if (Optical) OpticalParams(Query);
        return World->LineTraceSingleByChannel(Hit, Start, End, ECC_Visibility, Query) &&
            Hit.bBlockingHit && !Hit.bStartPenetrating && Hit.GetActor() && Hit.GetComponent() &&
            Hit.GetComponent()->Mobility == EComponentMobility::Static && Finite(Hit.ImpactPoint);
    }
    FCollisionQueryParams PreviewParams(bool Complex) const
    {
        FCollisionQueryParams P(SCENE_QUERY_STAT(ManualRoutePreview), Complex);
        P.bReturnFaceIndex = true; P.bFindInitialOverlaps = true;
        if (Camera.IsValid()) P.AddIgnoredActor(Camera.Get());
        // Ignore only the known parked observation fleet. A similarly named
        // environment actor must remain collision geometry.
        // selection_launch_request always parks five camera-calibration vehicles;
        // Count is the editable formation size, not that observation fleet size.
        constexpr int32 ParkedCount = 5;
        for (TActorIterator<AActor> It(World.Get()); It; ++It)
            for (int32 I = 1; I <= ParkedCount; ++I)
                if (It->GetName() == FString::Printf(TEXT("Drone%d"), I)) P.AddIgnoredActor(*It);
        return P;
    }
    FObject HitJson(const FHitResult& Hit) const
    {
        auto O = Object();
        O->SetBoolField(TEXT("blocking_hit"), Hit.bBlockingHit);
        O->SetBoolField(TEXT("start_penetrating"), Hit.bStartPenetrating);
        O->SetStringField(TEXT("actor_name"), Hit.GetActor() ? Hit.GetActor()->GetName() : TEXT(""));
        O->SetStringField(TEXT("actor_path"), Hit.GetActor() ? Hit.GetActor()->GetPathName() : TEXT(""));
        O->SetStringField(TEXT("component_path"), Hit.GetComponent() ? Hit.GetComponent()->GetPathName() : TEXT(""));
        O->SetNumberField(TEXT("hit_item"), Hit.Item);
        O->SetNumberField(TEXT("face_index"), Hit.FaceIndex);
        SetVector(O, TEXT("impact_world_ned_m"), Ned(Hit.ImpactPoint));
        SetVector(O, TEXT("trace_start_world_ned_m"), Ned(Hit.TraceStart));
        SetVector(O, TEXT("trace_end_world_ned_m"), Ned(Hit.TraceEnd));
        SetVector(O, TEXT("impact_normal_world_ned"), FVector(Hit.ImpactNormal.X, Hit.ImpactNormal.Y, -Hit.ImpactNormal.Z));
        O->SetStringField(TEXT("trace_channel"), TEXT("Visibility"));
        O->SetBoolField(TEXT("trace_complex"), true);
        if (const UStaticMeshComponent* Mesh = Cast<UStaticMeshComponent>(Hit.GetComponent()))
        {
            O->SetStringField(TEXT("mesh_path"), Mesh->GetStaticMesh() ? Mesh->GetStaticMesh()->GetPathName() : TEXT(""));
            FTransform Transform = Mesh->GetComponentTransform();
            if (const UInstancedStaticMeshComponent* Instances = Cast<UInstancedStaticMeshComponent>(Mesh))
                Instances->GetInstanceTransform(Hit.Item, Transform, true);
            SetVector(O, TEXT("instance_location_ue"), Transform.GetLocation());
            SetVector(O, TEXT("instance_scale"), Transform.GetScale3D());
            SetVector(O, TEXT("instance_rotation_degrees"), FVector(Transform.Rotator().Roll, Transform.Rotator().Pitch, Transform.Rotator().Yaw));
        }
        return O;
    }
    bool Same(const FHitResult& A, const FHitResult& B) const { return A.GetComponent() == B.GetComponent() && A.Item == B.Item; }

    bool RestoreInitialSelection()
    {
        if (!InitialSelection.IsValid()) return false;
        const FObject *Frame = nullptr, *Spawn = nullptr, *Support = nullptr;
        FVector Origin, WorldOrigin, CenterValue, Surface;
        double Units = 0., SavedHeight = 0., SavedHeading = 0.;
        FString SavedScene;
        if (!InitialSelection->TryGetStringField(TEXT("scene_id"), SavedScene) || SavedScene != Scene ||
            !InitialSelection->TryGetObjectField(TEXT("coordinate_frame"), Frame) ||
            !ReadVector(*Frame, TEXT("origin_ue_cm"), Origin) ||
            !ReadVector(*Frame, TEXT("world_origin_location_ue"), WorldOrigin) ||
            !(*Frame)->TryGetNumberField(TEXT("world_to_meters"), Units) ||
            FVector::Dist(Origin, SimMode->getGlobalNedTransform().getGlobalOffset()) > .01 ||
            FVector::Dist(WorldOrigin, FVector(World->OriginLocation)) > .01 || FMath::Abs(Units - Scale()) > .001 ||
            !InitialSelection->TryGetObjectField(TEXT("spawn"), Spawn) ||
            !(*Spawn)->TryGetObjectField(TEXT("support_hit"), Support) ||
            !ReadVector(*Spawn, TEXT("center_world_ned_m"), CenterValue) ||
            !ReadVector(*Support, TEXT("impact_world_ned_m"), Surface) ||
            !(*Spawn)->TryGetNumberField(TEXT("height_above_support_m"), SavedHeight) ||
            !(*Spawn)->TryGetNumberField(TEXT("heading_degrees"), SavedHeading) ||
            !FMath::IsFinite(SavedHeight) || SavedHeight < 2. || SavedHeight > 30. ||
            !FMath::IsFinite(SavedHeading)) return false;
        const FObject *Landmark = nullptr, *LandmarkReference = nullptr, *SavedGeometry = nullptr;
        const FObject *Approach = nullptr, *ApproachReference = nullptr;
        const FValues* SavedSamples = nullptr;
        FVector SavedLandmark, SavedApproach;
        FString SavedName;
        if (Reuse == TEXT("all") && InitialSelection->TryGetObjectField(TEXT("landmark"), Landmark) &&
            (!(*Landmark)->TryGetObjectField(TEXT("hit_record"), LandmarkReference) ||
             !(*Landmark)->TryGetObjectField(TEXT("geometry_3d"), SavedGeometry) ||
             !(*Landmark)->TryGetArrayField(TEXT("surface_samples"), SavedSamples) ||
             !ReadVector(*LandmarkReference, TEXT("impact_world_ned_m"), SavedLandmark))) return false;
        if (Reuse == TEXT("all") && InitialSelection->TryGetObjectField(TEXT("approach"), Approach) &&
            (!(*Approach)->TryGetObjectField(TEXT("hit_record"), ApproachReference) ||
             !ReadVector(*Approach, TEXT("world_ned_m"), SavedApproach))) return false;
        double RestoredYaw = 0.;
        if (Approach && (*Approach)->HasField(TEXT("heading_degrees")) &&
            (!(*Approach)->TryGetNumberField(TEXT("heading_degrees"), RestoredYaw) ||
             !FMath::IsFinite(RestoredYaw) || FMath::Abs(RestoredYaw) > 180.)) return false;
        SpawnHit = *Support; SpawnSurface = Surface; SpawnCenterNed = CenterValue;
        Height = SavedHeight; Heading = FRotator::NormalizeAxis(SavedHeading);
        CameraPos = Ue(CenterValue); CameraRotation = FRotator(-10., Heading, 0.);
        Camera->SetActorLocationAndRotation(CameraPos, CameraRotation);
        if (Reuse == TEXT("all") && Landmark)
        {
            // Legacy evidence remains unchanged; new editing labels are English.
            if (!(*Landmark)->TryGetStringField(TEXT("name_en"), SavedName))
                SavedName = DefaultLandmarkName;
            LandmarkHit = *LandmarkReference; LandmarkPoint = SavedLandmark;
            Geometry = *SavedGeometry; SurfaceSamples = *SavedSamples; Name = SavedName;
        }
        if (Reuse == TEXT("all") && Approach)
        {
            ApproachHit = *ApproachReference; ApproachSurface = SavedApproach;
            if ((*Approach)->HasField(TEXT("heading_degrees"))) ApproachYawOverride = RestoredYaw;
        }
        Tool = Reuse == TEXT("all") ? 3 : 2;
        // Restored hits are merely editing inputs. Validate retraces their
        // identity, support and the newly selected formation in this scene.
        Preflight.Reset(); State = TEXT("editing");
        return true;
    }

    bool TryActivate()
    {
        if (Finished || Active || !GEngine || !FSlateApplication::IsInitialized() || !FPaths::FileExists(ReadyPath)) return false;
        for (const FWorldContext& Context : GEngine->GetWorldContexts())
        {
            UWorld* W = Context.World();
            if (!W || !W->IsGameWorld() || !W->HasBegunPlay() || !W->GetGameViewport()) continue;
            for (TActorIterator<ASimModeBase> It(W); It; ++It)
            {
                if (!It->HasActorBegunPlay() || !It->getApiProvider() || !It->isApiServerStarted()) continue;
                APlayerController* PC = W->GetFirstPlayerController();
                if (!PC || !PC->PlayerCameraManager) continue;
                World = W; SimMode = *It; Controller = PC; OldView = PC->GetViewTarget();
                OldCursor = PC->bShowMouseCursor;
                CameraPos = PC->PlayerCameraManager->GetCameraLocation();
                CameraRotation = PC->PlayerCameraManager->GetCameraRotation();
                FVector ViewNed;
                if (SiteMode && ReadVector(Request, TEXT("observer_ned_m"), ViewNed))
                {
                    CameraPos = Ue(ViewNed);
                    CameraRotation = FRotator(-22., Heading, 0.);
                }
                // A new picker gets a viewing position, not a selected spawn or landmark.
                // Start its streaming source here too: the car may not yet be loaded.
                if (!InitialSelection.IsValid() && Scene == TEXT("citysample") &&
                    W->GetMapName().EndsWith(TEXT("Big_City_LVL")))
                {
                    // Junction_RedSedan in Big City (two_junction_cars/verified.json).
                    const FVector CarBase = FVector(-69397., -17949., 69.69244) - FVector(W->OriginLocation);
                    const FVector LookAt = CarBase + FVector(0., 0., 85.);
                    CameraPos = CarBase + FVector(620., -370., 330.);
                    CameraRotation = (LookAt - CameraPos).Rotation();
                }
                FActorSpawnParameters Spawn;
                Spawn.Name = TEXT("ManualSelectionObserver");
                Spawn.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
                Camera = W->SpawnActor<ACameraActor>(ACameraActor::StaticClass(), CameraPos, CameraRotation, Spawn);
                if (!Camera.IsValid()) return false;
                Camera->GetCameraComponent()->SetFieldOfView(75.f);
                Camera->SetTickableWhenPaused(true);
                Streaming = NewObject<UWorldPartitionStreamingSourceComponent>(Camera.Get());
                Camera->AddInstanceComponent(Streaming.Get());
                Streaming->RegisterComponent(); Streaming->EnableStreamingSource();
                PC->bShowMouseCursor = true;
                PC->SetViewTarget(Camera.Get());
                PC->SetInputMode(FInputModeGameAndUI().SetHideCursorDuringCapture(false));
                SimMode->pause(true);
                Active = true;
                const bool Restored = RestoreInitialSelection();
                BuildHud();
                FSlateApplication::Get().RegisterInputPreProcessor(SharedThis(this), 0);
                if (SiteMode) Changed(TEXT("P 锁定初态，然后点击地标。"));
                else Changed(Restored ? (Reuse == TEXT("all") ? TEXT("已载入保存的点位，可切换编队后重新检查；保存不会启动采集。") : TEXT("已载入出生点，请继续选择新地标和到达位置。")) :
                    (InitialSelection.IsValid() ? TEXT("保存点位的坐标基准与本场景不一致，未恢复；请重新选点。") :
                    TEXT("P 记录当前相机位置为整队出生中心；或按 1 点选出生支撑面。随后选择 2 地标、3 到达位置。")));
                UE_LOG(LogManualSelection, Display, TEXT("Manual scene selection active: %s"), *Session);
                return true;
            }
        }
        return false;
    }

    TSharedRef<SWidget> Button(const TCHAR* Label, TFunction<void()> Action)
    {
        return SNew(SButton).Text(FText::FromString(Label)).OnClicked_Lambda([Action]() { Action(); return FReply::Handled(); });
    }
    void AdjustHeight(double Delta)
    {
        const double PreviousHeight = Height;
        Height = FMath::Clamp(Height + Delta, 2., 30.);
        if (SpawnHit.IsValid()) SpawnCenterNed.Z += PreviousHeight - Height;
        Changed(TEXT("出生高度已更改，请重新检查。"));
    }
    double ApproachYaw() const
    {
        if (ApproachYawOverride.IsSet()) return ApproachYawOverride.GetValue();
        if (LandmarkHit.IsValid() && ApproachHit.IsValid() && FVector::Dist2D(LandmarkPoint, ApproachSurface) > .01)
            return (LandmarkPoint - ApproachSurface).Rotation().Yaw;
        return Heading;
    }
    void AdjustApproachYaw(double Delta)
    {
        if (!ApproachHit.IsValid()) return;
        ApproachYawOverride = FRotator::NormalizeAxis(ApproachYaw() + Delta);
        Changed(TEXT("接近点朝向已更改；请重新检查。"));
    }
    #include "SitePicker.inl"

    void BuildHud()
    {
        auto Box = SNew(SVerticalBox);
        // Optional CitySample viewpoints: move ONLY the observer. P and the surface
        // click still measure real support / identity, and the default remains the sedan.
        if (Scene == TEXT("citysample") && World.IsValid() && World->GetMapName().EndsWith(TEXT("Big_City_LVL")))
        {
            struct FSurveyView { const TCHAR* Label; FVector Eye, Aim; };
            static const FSurveyView Views[] = {
                {TEXT("街角立钟"), {-71237,-18913,434}, {-70000,-20150,866}},
                {TEXT("广场遮阳伞"), {-59800,-19185,440}, {-61250,-19150,389}},
                {TEXT("施工箭头牌"), {-77249,-35671,437}, {-78150,-34150,521}},
            };
            Box->AddSlot().AutoHeight().Padding(3)[SNew(STextBlock).Text(FText::FromString(TEXT("开阔地标 · 只切换观察视角，不改已选点")))];
            auto Jump = SNew(SHorizontalBox);
            for (const FSurveyView& V : Views)
                Jump->AddSlot().AutoWidth().Padding(2)[Button(V.Label, [this,V]() {
                    if (!Camera.IsValid() || !World.IsValid() || SavePending || Finished) return;
                    Held.Empty(); Dragging = false;
                    CameraPos = V.Eye - FVector(World->OriginLocation);
                    CameraRotation = (V.Aim - V.Eye).Rotation();
                    Camera->SetActorLocationAndRotation(CameraPos, CameraRotation);
                    RefreshStreaming();
                })];
            Box->AddSlot().AutoHeight().Padding(2)[Jump];
        }
        if (SiteMode) BuildSiteFields(Box);
        else
        {
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).Text(FText::FromString(TEXT("场景内选点 / Scene selection")))];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("右键拖动转向；WASD/QE 移动；Shift 加速。\nP 记录相机 XYZ 与朝向；1 出生 / 2 地标 / 3 到达位置。\n勾选本组所需编队，Ctrl+S 检查并保存，继续选点。\nCtrl+A 全选编队；全部准备好后 Enter 保存并退出。")))];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("以当前相机位置设为出生中心 / P"), [this]() { CaptureCameraSpawn(); })];
        for (int32 Index = 1; Index <= 3; ++Index)
        {
            const FString Label = Index == 1 ? TEXT("1 点地面选择出生中心") : Index == 2 ? TEXT("2 选择地标表面") : TEXT("3 选择到达位置 XY");
            Box->AddSlot().AutoHeight().Padding(3)[Button(*Label, [this, Index]() { Tool = Index; Message = FString::Printf(TEXT("当前工具 %d：点击场景中的静态表面。"), Tool); })];
        }
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).Text_Lambda([this]() {
            return FText::FromString(FString::Printf(TEXT("%s  %d 架 | 离表面 %.2f m | 朝向 %.2f°"), *Formation, Count, Height, Heading)); })];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]() {
            if (!SpawnHit.IsValid()) return FText::FromString(TEXT("尚未记录整队出生中心；记录的是编队中心，不是单架无人机的位置。"));
            const FVector Saved = Center();
            return FText::FromString(FString::Printf(TEXT("已记录整队中心（NED 米，Z 向下）\nX %.2f / Y %.2f / Z %.2f\n自由移动视角不会改变此记录；各机位置按队形展开。"), Saved.X, Saved.Y, Saved.Z)); })];
        auto Adjust = SNew(SHorizontalBox);
        Adjust->AddSlot().AutoWidth()[Button(TEXT("高度−"), [this]() { AdjustHeight(-.5); })];
        Adjust->AddSlot().AutoWidth()[Button(TEXT("高度+"), [this]() { AdjustHeight(.5); })];
        Adjust->AddSlot().AutoWidth()[Button(TEXT("出生朝向−"), [this]() { Heading = FRotator::NormalizeAxis(Heading - 15.); Changed(TEXT("朝向已更改，请重新检查。")); })];
        Adjust->AddSlot().AutoWidth()[Button(TEXT("出生朝向+"), [this]() { Heading = FRotator::NormalizeAxis(Heading + 15.); Changed(TEXT("朝向已更改，请重新检查。")); })];
        Box->AddSlot().AutoHeight().Padding(3)[Adjust];
        Box->AddSlot().AutoHeight().Padding(3)[SNew(STextBlock).Text_Lambda([this]() {
            return FText::FromString(ApproachHit.IsValid() ? FString::Printf(TEXT("接近点朝向 %.1f°（绿色短箭头）"), ApproachYaw()) : FString(TEXT("接近点尚未选定"))); })];
        auto ArrivalDirection = SNew(SHorizontalBox);
        ArrivalDirection->AddSlot().AutoWidth()[Button(TEXT("接近朝向−15°"), [this]() { AdjustApproachYaw(-15.); })];
        ArrivalDirection->AddSlot().AutoWidth()[Button(TEXT("+15°"), [this]() { AdjustApproachYaw(15.); })];
        ArrivalDirection->AddSlot().AutoWidth()[Button(TEXT("指向地标"), [this]() {
            if (ApproachHit.IsValid()) { ApproachYawOverride.Reset(); Changed(TEXT("接近点恢复默认朝向。")); } })];
        Box->AddSlot().AutoHeight().Padding(3)[ArrivalDirection];
        auto Fleet = SNew(SHorizontalBox);
        Fleet->AddSlot().AutoWidth()[Button(TEXT("三角"), [this]() { Formation = TEXT("triangle"); Count = 3; Changed(TEXT("已选择三机三角编队。")); })];
        Fleet->AddSlot().AutoWidth()[Button(TEXT("V 形"), [this]() { Formation = TEXT("v"); Changed(TEXT("已选择 V 形。")); })];
        Fleet->AddSlot().AutoWidth()[Button(TEXT("圆形"), [this]() { Formation = TEXT("circle"); Changed(TEXT("已选择圆形。")); })];
        Fleet->AddSlot().AutoWidth()[Button(TEXT("机数−"), [this]() { Count = FMath::Max(3, Count - 1); Changed(TEXT("机数已更改。")); })];
        Fleet->AddSlot().AutoWidth()[Button(TEXT("机数+"), [this]() { if (Formation != TEXT("triangle")) Count = FMath::Min(5, Count + 1); Changed(TEXT("三角固定3机；其他队形最多5机。")); })];
        Box->AddSlot().AutoHeight().Padding(3)[Fleet];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("同一组点位批量保存（可多选；未勾选时保存当前编队）")))];
        for (int32 Row = 0; Row < 3; ++Row)
        {
            auto Choices = SNew(SHorizontalBox);
            const int32 Begin = Row == 0 ? 0 : Row == 1 ? 1 : 4;
            const int32 End = Row == 0 ? 1 : Row == 1 ? 4 : 7;
            for (int32 Index = Begin; Index < End; ++Index)
                Choices->AddSlot().AutoWidth().Padding(3)[SNew(SCheckBox)
                    .IsChecked_Lambda([this,Index]() { return CheckedVariants.Contains(Index) ? ECheckBoxState::Checked : ECheckBoxState::Unchecked; })
                    .OnCheckStateChanged_Lambda([this,Index](ECheckBoxState Value) {
                        if (Value == ECheckBoxState::Checked) CheckedVariants.Add(Index); else CheckedVariants.Remove(Index); })
                    [SNew(STextBlock).Text(FText::FromString(VariantLabel(Variants[Index])))]];
            Box->AddSlot().AutoHeight().Padding(2)[Choices];
        }
        auto SelectVariants = SNew(SHorizontalBox);
        SelectVariants->AddSlot().AutoWidth()[Button(TEXT("全选编队 / Ctrl+A"), [this]() { for (int32 I=0; I<Variants.Num(); ++I) CheckedVariants.Add(I); })];
        SelectVariants->AddSlot().AutoWidth()[Button(TEXT("清空勾选"), [this]() { CheckedVariants.Empty(); })];
        Box->AddSlot().AutoHeight().Padding(3)[SelectVariants];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("地标英文名称（可含空格），例如 Blue Mailbox Surface。只测量选中局部区域，不宣称完整物体尺寸。")))];
        Box->AddSlot().AutoHeight().Padding(4)[SAssignNew(NameBox, SEditableTextBox).Text(FText::FromString(Name)).OnTextChanged_Lambda([this](const FText& T) {
            if (!Name.Equals(T.ToString())) { Name = T.ToString(); Changed(TEXT("目标名称已更改，请重新检查。")); } })];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]() { return FText::FromString(Message); })];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("到达位置决定整队中心 XY；高度单独解析。检查配置会严格检查出生编队；到达槽位仅作提示，路线须另行预览。保存配置不会开始采集。")))];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("检查当前配置（不退出）"), [this]() { Validate(); })];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("保存所选编队，继续选点 / Ctrl+S"), [this]() { RequestBatchSave(false); })];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("保存所选编队并退出 / Enter"), [this]() { RequestSaveExit(); })];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("轻量预检（不飞、不录）"), [this]() { RequestPreview(); })];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("保存本组，保留出生点选下一个地标"), [this]() { NextLandmarkAfterSave = true; RequestBatchSave(false); })];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]() { return FText::FromString(SavedSummary); })];
        Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]() { return FText::FromString(PreviewMessage); })];
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("取消本次选点 / Escape"), [this]() { Cancel(); })];
        }
        Panel = SNew(SBox).IsEnabled_Lambda([this]() { return !SavePending; }).WidthOverride(410).MaxDesiredHeight_Lambda([this]() {
            int32 W = 0, H = 0; if (Controller.IsValid()) Controller->GetViewportSize(W, H);
            return FMath::Max(300.f, H / FSlateApplication::Get().GetApplicationScale() - 24.f);
        })[SNew(SBorder).Padding(8).BorderBackgroundColor(FLinearColor(.015f,.02f,.03f,.94f))[SNew(SScrollBox) + SScrollBox::Slot()[Box]]];
        Hud = SNew(SHorizontalBox)
            + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Top).Padding(8)[Panel.ToSharedRef()]
            + SHorizontalBox::Slot().FillWidth(1)[SNew(SBox).Visibility(EVisibility::HitTestInvisible)];
        World->GetGameViewport()->AddViewportWidgetContent(Hud.ToSharedRef(), 1000);
    }

    void Changed(const FString& Reason)
    {
        if (Finished) return;
        ClearPreview();
        ++Revision; State = TEXT("editing"); Preflight.Reset(); Message = Reason; Dirty = true;
        // Withdraw ready synchronously; service must never commit an old ready record after an edit.
        Write();
    }
    // Programmatic updates must also update Slate, without a second Changed()/revision.
    void SetNameText(const FString& Value)
    {
        Name = Value;
        if (NameBox.IsValid()) NameBox->SetText(FText::FromString(Name));
    }
    void NewLandmark()
    {
        LandmarkHit.Reset(); ApproachHit.Reset(); ApproachYawOverride.Reset(); Geometry.Reset(); SurfaceSamples.Empty();
        SetNameText(DefaultLandmarkName);
        Tool = 2;
        Changed(TEXT("出生中心和编队已保留，请选择新地标和到达位置；已保存配置不受影响。"));
    }
    bool OverPanel(const FVector2D& P) const { return Panel.IsValid() && Panel->GetCachedGeometry().IsUnderLocation(P); }
    bool InViewport(const FVector2D& P) const
    {
        const auto Viewport = FSlateApplication::Get().GetGameViewport();
        return Viewport.IsValid() && Viewport->GetCachedGeometry().IsUnderLocation(P);
    }
    bool HasTextFocus() const { return NameBox.IsValid() && NameBox->HasKeyboardFocus(); }
    bool IsNavigation(const FKey& Key) const
    {
        return Key == EKeys::W || Key == EKeys::A || Key == EKeys::S || Key == EKeys::D || Key == EKeys::Q || Key == EKeys::E ||
            Key == EKeys::LeftShift || Key == EKeys::RightShift;
    }
    bool HandleKeyDownEvent(FSlateApplication&, const FKeyEvent& E) override
    {
        if (!Active || Finished || HasTextFocus()) return false;
        if (SavePending) return true;
        const FKey Key = E.GetKey();
        if (SiteMode && Key == EKeys::F2)
        {
            if (!E.IsRepeat() && LandmarkHit.IsValid() && NameBox.IsValid())
                FSlateApplication::Get().SetKeyboardFocus(NameBox, EFocusCause::SetDirectly);
            return true;
        }
        if (SiteMode && E.IsControlDown()) return true;
        if (SiteMode && (Key==EKeys::One || Key==EKeys::Three)) return true;
        if (SiteMode && Key==EKeys::Enter) { if (!E.IsRepeat()) RequestSiteSave(false); return true; }
        if (E.IsControlDown() && Key == EKeys::S) { if (!E.IsRepeat()) RequestBatchSave(false); return true; }
        if (E.IsControlDown() && Key == EKeys::A)
        { if (!E.IsRepeat()) for (int32 I=0; I<Variants.Num(); ++I) CheckedVariants.Add(I); return true; }
        if (IsNavigation(Key)) { Held.Add(Key); return true; }
        if (E.IsRepeat()) return true;
        if (Key == EKeys::One) Tool = 1;
        else if (Key == EKeys::Two) Tool = 2;
        else if (Key == EKeys::Three) Tool = 3;
        else if (Key == EKeys::P) CaptureCameraSpawn();
        else if (Key == EKeys::Enter) RequestSaveExit();
        else if (Key == EKeys::Escape) Cancel();
        // Consume game key bindings in selection mode (including AirSim reset).
        return true;
    }
    bool HandleKeyUpEvent(FSlateApplication&, const FKeyEvent& E) override
    {
        Held.Remove(E.GetKey());
        return Active && !Finished && !HasTextFocus();
    }
    bool HandleMouseButtonDownEvent(FSlateApplication&, const FPointerEvent& E) override
    {
        if (!Active || Finished || SavePending || OverPanel(E.GetScreenSpacePosition()) || !InViewport(E.GetScreenSpacePosition())) return false;
        if (HasTextFocus()) FSlateApplication::Get().ClearKeyboardFocus(EFocusCause::Mouse);
        if (E.GetEffectingButton() == EKeys::RightMouseButton) { Dragging = true; return true; }
        if (E.GetEffectingButton() == EKeys::LeftMouseButton) { Pick(E.GetScreenSpacePosition()); return true; }
        return false;
    }
    bool HandleMouseButtonUpEvent(FSlateApplication&, const FPointerEvent& E) override
    {
        if (E.GetEffectingButton() == EKeys::RightMouseButton && Dragging) { Dragging = false; return true; }
        return false;
    }
    bool HandleMouseMoveEvent(FSlateApplication&, const FPointerEvent& E) override
    {
        if (!Active || Finished || !Dragging) return false;
        CameraRotation.Yaw += E.GetCursorDelta().X * .15;
        CameraRotation.Pitch = FMath::Clamp(CameraRotation.Pitch - E.GetCursorDelta().Y * .15, -85., 85.);
        CameraRotation.Roll = 0.;
        return true;
    }
    void Tick(const float, FSlateApplication&, TSharedRef<ICursor>) override {}

    void RefreshStreaming()
    {
        // UWorld's normal streaming-state update is skipped while game-paused.
        // Progress scene loading without advancing AirSim physics or actor ticks.
        if (auto* Partition = World->GetSubsystem<UWorldPartitionSubsystem>()) Partition->OnUpdateStreamingState();
        World->UpdateLevelStreaming();
    }
    void CaptureCameraSpawn()
    {
        if (!Active || Finished || !Camera.IsValid()) return;
        RefreshStreaming();
        if (!Streaming.IsValid() || !Streaming->IsStreamingCompleted())
        { Message = TEXT("当前位置场景尚未加载完成，请稍候再记录相机位置。"); return; }
        const FVector ObserverWorld = Camera->GetActorLocation();
        const FVector CapturedCenter = Ned(ObserverWorld);
        // Shared NED preserves UE X/Y axes; the horizontal yaw has the same sign.
        const double CapturedHeading = FRotator::NormalizeAxis(Camera->GetActorRotation().Yaw);
        FHitResult Support;
        if (!Finite(CapturedCenter) || !FMath::IsFinite(CapturedHeading) ||
            !Trace(ObserverWorld, ObserverWorld - FVector::UpVector * Scale() * 50., Support) || Support.ImpactNormal.Z < .9)
        { Message = TEXT("相机正下方 50 米内没有有效近水平静态支撑面，未更改已记录的出生中心。"); return; }
        const FVector CapturedSurface = Ned(Support.ImpactPoint);
        const double CapturedHeight = CapturedSurface.Z - CapturedCenter.Z;
        if (!FMath::IsFinite(CapturedHeight) || CapturedHeight < 2. || CapturedHeight > 30.)
        { Message = TEXT("相机须位于下方支撑面上方 2–30 米；请移动相机后重试，已记录的出生中心未更改。"); return; }
        SpawnHit = HitJson(Support);
        SpawnSurface = CapturedSurface;
        SpawnCenterNed = CapturedCenter;
        Height = CapturedHeight;
        Heading = CapturedHeading;
        if (SiteMode) { Tool=2; Changed(TEXT("初态已锁定；请点击一个静态目标。")); return; }
        Changed(TEXT("已记录当前相机 XYZ 与水平朝向为整队初态；整队槽位仍须检查。可继续移动视角选择地标和接近点。"));
    }
    void Pick(const FVector2D& Screen)
    {
        RefreshStreaming();
        if (!Streaming.IsValid() || !Streaming->IsStreamingCompleted()) { Message = TEXT("当前位置场景尚未加载完成，请稍候。未保存点击。 "); return; }
        const auto Viewport = FSlateApplication::Get().GetGameViewport();
        const FGeometry& V = Viewport->GetCachedGeometry();
        const FVector2D Local = V.AbsoluteToLocal(Screen);
        int32 Width, HeightPixels; Controller->GetViewportSize(Width, HeightPixels);
        const FVector2D Size = V.GetLocalSize();
        FVector Start, Direction;
        if (Size.X <= 0 || Size.Y <= 0 || !Controller->DeprojectScreenPositionToWorld(Local.X * Width / Size.X, Local.Y * HeightPixels / Size.Y, Start, Direction)) return;
        FHitResult Hit;
        if (!Trace(Start, Start + Direction * Scale() * 250., Hit, Tool == 2)) { Message = TEXT("未命中有效静态表面。请选已加载、具有碰撞几何的物体。 "); return; }
        if (Tool == 1 && Hit.ImpactNormal.Z < .9) { Message = TEXT("出生位置需要近水平支撑面。 "); return; }
        if (Tool == 1) { SpawnHit = HitJson(Hit); SpawnSurface = Ned(Hit.ImpactPoint); SpawnCenterNed = SpawnSurface - FVector(0, 0, Height); Changed(TEXT("出生中心已选定；调整高度/朝向后选择地标。")); }
        else if (Tool == 3) { ApproachHit = HitJson(Hit); ApproachSurface = Ned(Hit.ImpactPoint); ApproachYawOverride.Reset(); Changed(TEXT("到达位置 XY 已选定；高度由路线自动选择。")); }
        else
        {
            const FObject Picked = HitJson(Hit);
            if (LandmarkHit.IsValid() && (!LandmarkHit->GetStringField(TEXT("component_path")).Equals(Picked->GetStringField(TEXT("component_path"))) ||
                LandmarkHit->GetIntegerField(TEXT("hit_item")) != Hit.Item)) SetNameText(DefaultLandmarkName);
            LandmarkHit = Picked; LandmarkPoint = Ned(Hit.ImpactPoint);
            if (SiteMode) InstanceBounds = SiteBodyBounds(Hit,SimMode->getGlobalNedTransform());
            Survey(Hit);
            if (SiteMode) { Changed(TEXT("已选中地标。按 F2 或点击名称框可命名；也可保留默认名称。")); return; }
            Changed(Geometry.IsValid() ? TEXT("地标表面区域已测量。请核对名称并选择接近点。") : TEXT("命中区域无法取得足够同实例测量点，请换一个可辨识表面。"));
        }
    }
    void Survey(const FHitResult& Reference)
    {
        SurfaceSamples.Empty(); Geometry.Reset();
        FVector Normal = Reference.ImpactNormal.GetSafeNormal();
        FVector Side = FVector::CrossProduct(FVector::UpVector, Normal).GetSafeNormal();
        if (Side.IsNearlyZero()) Side = FVector::RightVector;
        const double Unit = Scale();
        TArray<FVector> Points;
        double MinZ = TNumericLimits<double>::Max(), MaxZ = -TNumericLimits<double>::Max();
        // This measures a local observation region, not the full object's bounds.
        for (int32 Z = -6; Z <= 6; ++Z)
            for (int32 X = -4; X <= 4; ++X)
            {
                const FVector At = Reference.ImpactPoint + Side * (X * .05 * Unit) + FVector::UpVector * (Z * .05 * Unit);
                FHitResult Hit;
                if (!Trace(At + Normal * Unit * 1.5, At - Normal * Unit * 1.5, Hit, true) || !Same(Reference, Hit)) continue;
                const FVector Point = Ned(Hit.ImpactPoint);
                if (Points.ContainsByPredicate([&](const FVector& P) { return FVector::Dist(P, Point) < .03; })) continue;
                Points.Add(Point); SurfaceSamples.Add(MakeShared<FJsonValueObject>(HitJson(Hit)));
                MinZ = FMath::Min(MinZ, Point.Z); MaxZ = FMath::Max(MaxZ, Point.Z);
            }
        if (Points.Num() < 9 || MaxZ - MinZ < .06) return;
        Geometry = Object();
        Geometry->SetStringField(TEXT("schema"), TEXT("landmark-geometry-3d-v1"));
        Geometry->SetStringField(TEXT("status"), TEXT("registered_surface_vertical_section"));
        Geometry->SetStringField(TEXT("coordinate_frame"), TEXT("airsim_world_ned_m"));
        SetVector(Geometry, TEXT("middle_world_ned_m"), FVector(LandmarkPoint.X, LandmarkPoint.Y, (MinZ + MaxZ) / 2));
        Geometry->SetNumberField(TEXT("top_world_ned_z_m"), MinZ);
        Geometry->SetNumberField(TEXT("bottom_world_ned_z_m"), MaxZ);
        Geometry->SetNumberField(TEXT("height_m"), MaxZ - MinZ);
        Geometry->SetStringField(TEXT("scope"), TEXT("selected_local_observation_region_not_whole_object"));
        Geometry->SetStringField(TEXT("method"), TEXT("identity-matched actual visibility rays over a 0.4m x 0.6m local region at 0.05m spacing"));
        Geometry->SetBoolField(TEXT("full_object_bounds_verified"), false);
        Geometry->SetBoolField(TEXT("flight_validated"), false);
        Geometry->SetStringField(TEXT("source_evidence"), Output);
    }

    TArray<FVector> Offsets(double SlotHeading) const
    {
        TArray<FVector> Values;
        if (Formation == TEXT("triangle")) Values = {FVector(-1,-2,0), FVector(2,0,0), FVector(-1,2,0)};
        else if (Formation == TEXT("circle"))
        {
            double Radius = FMath::Max(3., 3. / (2 * FMath::Sin(PI / Count)));
            for (int32 I = 0; I < Count; ++I) Values.Add(FVector(Radius * FMath::Cos(2*PI*I/Count), Radius * FMath::Sin(2*PI*I/Count), 0));
        }
        else
        {
            if (Count % 2) Values.Add(FVector::ZeroVector);
            for (int32 I = 1; I <= Count/2; ++I)
            {
                const double Depth = Count % 2 ? 3.*I : 3.*(I-1);
                Values.Add(FVector(-Depth,-3.*I,0)); Values.Add(FVector(-Depth,3.*I,0));
            }
            FVector Mean = FVector::ZeroVector;
            for (const FVector& P : Values) Mean += P;
            Mean /= Values.Num(); for (FVector& P : Values) P -= Mean;
        }
        const double Yaw = FMath::DegreesToRadians(SlotHeading), C = FMath::Cos(Yaw), S = FMath::Sin(Yaw);
        for (FVector& P : Values) P = FVector(C*P.X-S*P.Y, S*P.X+C*P.Y, P.Z);
        return Values;
    }
    FValues SpawnSlots() const
    {
        FValues Slots;
        int32 Index = 0;
        for (const FVector& Offset : Offsets(Heading))
        {
            auto Row = Object();
            Row->SetStringField(TEXT("vehicle_name"), FString::Printf(TEXT("Drone%d"), ++Index));
            SetVector(Row, TEXT("position_world_ned_m"), Center()+Offset);
            Slots.Add(MakeShared<FJsonValueObject>(Row));
        }
        return Slots;
    }
    bool CheckSpawnBodyClearance(const FValues& Slots, TArray<FString>& Reasons) const
    {
        const UPrimitiveComponent* Body = nullptr;
        for (TActorIterator<APawn> It(World.Get()); It; ++It)
            if (It->GetName() == TEXT("Drone1"))
            {
                Body = Cast<UPrimitiveComponent>(It->GetRootComponent());
                break;
            }
        if (!Body) { Reasons.Add(TEXT("出生净空预检缺少 AirSim 机体碰撞通道")); return false; }
        const ECollisionChannel Channel = Body->GetCollisionObjectType();
        auto Simple = PreviewParams(false), Complex = PreviewParams(true);
        const auto Shape = FCollisionShape::MakeSphere(80.f); // UE cm, same as the landing grid sensor.
        auto Sweep = [&](const FVector& Start, const FVector& End, FHitResult& Nearest, bool& HitComplex)
        {
            const bool SimpleHit = World->SweepSingleByChannel(Nearest, Start, End, FQuat::Identity, Channel, Shape, Simple);
            FHitResult Detail;
            const bool ComplexHit = World->SweepSingleByChannel(Detail, Start, End, FQuat::Identity, Channel, Shape, Complex);
            HitComplex = ComplexHit && (!SimpleHit || Detail.Time < Nearest.Time);
            if (HitComplex) Nearest = Detail;
            return SimpleHit || ComplexHit;
        };
        bool Good = true;
        for (const auto& Slot : Slots)
        {
            const auto Row = Slot->AsObject(); FVector Point;
            if (!ReadVector(Row, TEXT("position_world_ned_m"), Point)) return false;
            const FVector Start = Ue(Point);
            FHitResult Hit; bool HitComplex = false;
            const bool TransitBlocked = Sweep(Start, Start, Hit, HitComplex);
            const bool Support = !TransitBlocked && Sweep(Start, Start - FVector::UpVector*Scale()*40., Hit, HitComplex);
            const bool Flat = Support && !Hit.bStartPenetrating && Hit.ImpactNormal.Z >= .98f && Finite(Hit.ImpactPoint);
            const double Clearance = Support && Finite(Hit.ImpactPoint) ? (Start.Z - Hit.ImpactPoint.Z) / Scale() : -1.;
            const bool Pass = Flat && Clearance >= 2.;
            const FString Label = TransitBlocked ? TEXT("path_blocked") : !Support ? TEXT("miss") : Flat ? TEXT("flat") : TEXT("blocked");
            auto Evidence = Object();
            Evidence->SetBoolField(TEXT("pass"), Pass);
            Evidence->SetStringField(TEXT("label"), Label);
            Evidence->SetNumberField(TEXT("clearance_m"), Clearance);
            Evidence->SetNumberField(TEXT("sphere_radius_cm"), 80.);
            Evidence->SetNumberField(TEXT("minimum_clearance_m"), 2.);
            if (Support)
            {
                const auto SupportHit = HitJson(Hit);
                SupportHit->SetStringField(TEXT("trace_channel"), UEnum::GetValueAsString(Channel));
                SupportHit->SetBoolField(TEXT("trace_complex"), HitComplex);
                Evidence->SetObjectField(TEXT("support_hit"), SupportHit);
            }
            Row->SetObjectField(TEXT("body_clearance"), Evidence);
            if (!Pass)
                Reasons.Add(FString::Printf(TEXT("%s 出生机体净空（80cm 球扫）：%s；至少需要 2.00m"),
                    *Row->GetStringField(TEXT("vehicle_name")),
                    Flat ? *FString::Printf(TEXT("实测 %.2fm"), Clearance) :
                    TransitBlocked ? TEXT("槽位碰撞") : Support ? TEXT("下方首个碰撞面非水平或起始重叠") : TEXT("未找到支撑面")));
            Good &= Pass;
        }
        return Good && Slots.Num() == Count;
    }
    bool ReferenceCurrent(FObject& Reference, bool Support, FObject& Evidence, bool Horizontal = true)
    {
        Evidence = Object();
        Evidence->SetStringField(TEXT("scope"), Support ? (Horizontal ? TEXT("same_position_horizontal_support") : TEXT("same_static_approach_anchor")) : TEXT("strict_landmark_identity"));
        Evidence->SetBoolField(TEXT("pass"), false);
        if (!Reference.IsValid()) return false;
        Evidence->SetObjectField(TEXT("original"), Reference);
        FVector Start, End, Point, OldNormal;
        if (!ReadVector(Reference, TEXT("trace_start_world_ned_m"), Start) ||
            !ReadVector(Reference, TEXT("trace_end_world_ned_m"), End) ||
            !ReadVector(Reference, TEXT("impact_world_ned_m"), Point) ||
            !ReadVector(Reference, TEXT("impact_normal_world_ned"), OldNormal))
        { Evidence->SetStringField(TEXT("reason"), TEXT("invalid_reference")); return false; }
        FHitResult Hit;
        if (!Trace(Ue(Start), Ue(End), Hit, !Support))
        { Evidence->SetStringField(TEXT("reason"), TEXT("no_valid_static_hit")); return false; }
        const auto Observed = HitJson(Hit);
        Evidence->SetObjectField(TEXT("observed"), Observed);
        const bool Component = Hit.GetComponent()->GetPathName() == Reference->GetStringField(TEXT("component_path"));
        const bool Item = Hit.Item == static_cast<int32>(Reference->GetNumberField(TEXT("hit_item")));
        const double Error = FVector::Dist(Ned(Hit.ImpactPoint), Point);
        const FVector Normal(Hit.ImpactNormal.X, Hit.ImpactNormal.Y, -Hit.ImpactNormal.Z);
        const bool FastGeo = Hit.GetComponent()->GetClass()->GetName() == TEXT("FastGeoSurrogateComponent");
        const bool Passed = SelectionReferencePass(true, Component, Item, Error, Support, FastGeo,
            OldNormal.Z, Normal.Z, FVector::Dist(OldNormal, Normal), Horizontal);
        Evidence->SetBoolField(TEXT("component_matches"), Component);
        Evidence->SetBoolField(TEXT("item_matches"), Item);
        Evidence->SetNumberField(TEXT("surface_error_m"), Error);
        Evidence->SetBoolField(TEXT("support_remeasured"), Passed && Support && !Item);
        Evidence->SetBoolField(TEXT("pass"), Passed);
        Evidence->SetStringField(TEXT("reason"), Passed ? (Item ? TEXT("exact_identity") : TEXT("fastgeo_support_remeasured")) :
            (!Component ? TEXT("component_changed") : Error > .05 ? TEXT("surface_position_changed") :
             !Item ? TEXT("instance_identity_changed") : TEXT("support_normal_changed")));
        // Keep both observations above. Do not alter the selected center/goal or
        // ever rewrite a landmark to the newly hit instance.
        if (Passed && Support) Reference = Observed;
        return Passed;
    }
    static bool ValidLandmarkName(const FString& Value)
    {
        bool HasLetter = false, InvalidName = false;
        for (TCHAR C : Value)
        {
            const bool Letter = (C >= 'A' && C <= 'Z') || (C >= 'a' && C <= 'z');
            HasLetter |= Letter;
            InvalidName |= !(Letter || (C >= '0' && C <= '9') || C == ' ' || C == '-' || C == '\'' || C == '(' || C == ')');
        }
        return Value.TrimStartAndEnd().Len()<=60 && !InvalidName && HasLetter;
    }
    void Validate()
    {
        if (Finished || SavePending) return;
        Changed(TEXT("正在检查选中位置。"));
        if (!SpawnHit.IsValid() || !LandmarkHit.IsValid() || !ApproachHit.IsValid() || !Geometry.IsValid()) { Message = TEXT("请依次选择出生中心、有效地标区域和到达位置。 "); Write(); return; }
        if (!ValidLandmarkName(Name))
        { Message = TEXT("名称须为1–60个英文字符，可含空格、数字、连字符、撇号和括号；不能含中文、换行或指令分隔符。"); Write(); return; }
        RefreshStreaming();
        if (!Streaming.IsValid() || !Streaming->IsStreamingCompleted()) { Message = TEXT("正在加载场景，请加载完成后重试。 "); Write(); return; }
        Preflight = Object();
        FObject SpawnIdentity, LandmarkIdentity, ApproachIdentity;
        const bool SpawnCurrent = ReferenceCurrent(SpawnHit, true, SpawnIdentity);
        const bool LandmarkCurrent = ReferenceCurrent(LandmarkHit, false, LandmarkIdentity);
        const bool ApproachCurrent = ReferenceCurrent(ApproachHit, true, ApproachIdentity, false);
        const bool Identity = SpawnCurrent && LandmarkCurrent && ApproachCurrent;
        auto Identities = Object();
        Identities->SetObjectField(TEXT("spawn"), SpawnIdentity);
        Identities->SetObjectField(TEXT("landmark"), LandmarkIdentity);
        Identities->SetObjectField(TEXT("approach"), ApproachIdentity);
        Preflight->SetObjectField(TEXT("identity_checks"), Identities);
        FValues SpawnRecords = SpawnSlots();
        TArray<FString> SpawnBodyReasons;
        const bool SpawnBodyGood = CheckSpawnBodyClearance(SpawnRecords, SpawnBodyReasons);
        const bool Separate = FVector::Dist2D(ApproachSurface, Center()) >= .2;
        Preflight->SetStringField(TEXT("schema"), TEXT("manual-selection-preflight-v3"));
        Preflight->SetStringField(TEXT("scope"), TEXT("startup_geometry_only"));
        Preflight->SetBoolField(TEXT("spawn_body_clearance_pass"), SpawnBodyGood);
        Preflight->SetBoolField(TEXT("geometry_complete"), true);
        Preflight->SetBoolField(TEXT("selection_identity_current"), Identity);
        Preflight->SetBoolField(TEXT("streaming_complete"), true);
        Preflight->SetBoolField(TEXT("route_checked"), false);
        Preflight->SetBoolField(TEXT("flight_verified"), false);
        const FVector PopulationCenter = (Center() + ApproachSurface) * .5;
        const double PopulationRadius = FMath::Min(400., FVector::Dist(Center(), ApproachSurface) * .5 + 100.);
        const auto Population = ReadScenePopulation(World.Get(), Ue(PopulationCenter), PopulationRadius * Scale());
        Preflight->SetObjectField(TEXT("scene_population"), Population);
        Preflight->SetArrayField(TEXT("spawn_slots"), SpawnRecords);
        const bool Passed = Identity && SpawnBodyGood && Separate && Population->GetBoolField(TEXT("pass"));
        Preflight->SetBoolField(TEXT("pass"), Passed);
        if (Passed)
        {
            State = TEXT("ready");
            Message = TEXT("选点可保存；出生机体检查通过。轻量预检可检查首视角和静态路线，不实飞、不录制。");
        }
        else
        {
            TArray<FString> Reasons = MoveTemp(SpawnBodyReasons);
            if (!Population->GetBoolField(TEXT("pass"))) Reasons.Add(TEXT("场景人车核查失败，请重新加载选点场景"));
            if (!SpawnCurrent) Reasons.Add(TEXT("出生支撑面复核失败: ") + SpawnIdentity->GetStringField(TEXT("reason")));
            if (!LandmarkCurrent) Reasons.Add(TEXT("地标实例复核失败: ") + LandmarkIdentity->GetStringField(TEXT("reason")));
            if (!ApproachCurrent) Reasons.Add(TEXT("到达点表面复核失败: ") + ApproachIdentity->GetStringField(TEXT("reason")));
            if (!Separate) Reasons.Add(TEXT("到达点须与出生中心至少相距0.2米，以定义移动方向"));
            Message = TEXT("选点配置未通过：") + FString::Join(Reasons, TEXT("；")) + TEXT("。尚未进行路线验证。");
        }
        Write();
    }

    FString VariantLabel(const FSaveVariant& Variant) const
    {
        const TCHAR* Label = Variant.Formation == TEXT("triangle") ? TEXT("三角") : Variant.Formation == TEXT("v") ? TEXT("V 形") : TEXT("圆形");
        return FString::Printf(TEXT("%s %d机"), Label, Variant.Count);
    }

    void RequestSaveExit() { RequestBatchSave(true); }

    void RequestBatchSave(bool Exit)
    {
        if (Finished || SavePending) return;
        SaveQueue.Empty(); SaveFailures.Empty(); SaveIndex = 0; ExitAfterSave = Exit;
        if (Exit) NextLandmarkAfterSave = false;
        for (int32 Index = 0; Index < Variants.Num(); ++Index)
            if (CheckedVariants.Contains(Index)) SaveQueue.Add(Variants[Index]);
        if (SaveQueue.IsEmpty()) SaveQueue.Add({Formation,Count});
        SaveNextVariant();
    }

    void SaveNextVariant()
    {
        while (SaveIndex < SaveQueue.Num())
        {
            const auto Variant = SaveQueue[SaveIndex];
            if (Formation != Variant.Formation || Count != Variant.Count)
            {
                Formation = Variant.Formation; Count = Variant.Count;
                Changed(TEXT("逐项检查本组点位的所选编队。"));
            }
            if (State != TEXT("ready")) Validate();
            if (State != TEXT("ready"))
            {
                SaveFailures.Add(VariantLabel(Variant) + TEXT(": ") + Message);
                ++SaveIndex;
                continue;
            }
            // Each choice is measured by UE, then frozen by the regular backend
            // save path. Never clone another formation's clearance evidence.
            RequestSaveVariant(ExitAfterSave && SaveFailures.IsEmpty() && SaveIndex == SaveQueue.Num()-1);
            return;
        }
        SaveQueue.Empty();
        if (!SaveFailures.IsEmpty())
        {
            NextLandmarkAfterSave = false;
            Message = TEXT("可用组合已保存；以下组合未保存，窗口保留，请调整或取消勾选后重试：\n") + FString::Join(SaveFailures,TEXT("\n"));
        }
        else if (NextLandmarkAfterSave)
        {
            NextLandmarkAfterSave = false;
            NewLandmark();
            Message = TEXT("本组所选编队已保存，出生点和编队勾选已保留，请选下一个地标和到达位置。 ");
        }
        else Message = TEXT("本组所选编队已保存，可继续选点或调整；全部完成后按 Enter 保存退出。");
        Write();
    }

    void RequestSaveVariant(bool Exit, const TCHAR* SiteAction = nullptr)
    {
        if (Finished || SavePending) return;
        if (State != TEXT("ready")) Validate();
        if (State != TEXT("ready")) return;
        SaveNonce = FGuid::NewGuid().ToString(EGuidFormats::Digits);
        auto Trigger = Object();
        Trigger->SetStringField(TEXT("schema"), TEXT("manual-selection-save-exit-trigger-v1"));
        Trigger->SetStringField(TEXT("session_id"), Session);
        Trigger->SetNumberField(TEXT("revision"), Revision);
        Trigger->SetStringField(TEXT("nonce"), SaveNonce);
        Trigger->SetStringField(TEXT("action"), SiteAction ? SiteAction : (Exit ? TEXT("save_exit") : TEXT("save_continue")));
        // The backend freezes the normal validated snapshot before closing UE.
        // Never interpret a local result-file write as a successful save.
        SavePending = true;
        Held.Empty(); Dragging = false;
        Message = FString::Printf(TEXT("正在保存 %d/%d：%s；不会启动采集。"), SaveIndex+1, SaveQueue.Num(), *VariantLabel({Formation,Count}));
        if (SiteAction) Message = TEXT("已请求保存点位，等待服务回执。");
        Write();
        if (!WriteObjectFile(FPaths::Combine(FPaths::GetPath(Output), TEXT("save-exit-trigger.json")), Trigger))
        {
            SavePending = false; SaveQueue.Empty(); NextLandmarkAfterSave = false;
            if (SiteMode) { State = TEXT("editing"); Preflight.Reset(); }
            Message = TEXT("无法提交保存请求，已保存配置保留，请重试。"); Write();
        }
    }

    void RequestPreview()
    {
        if (State != TEXT("ready")) Validate();
        if (State != TEXT("ready")) return;
        auto Trigger = Object();
        Trigger->SetStringField(TEXT("schema"), TEXT("manual-selection-preview-trigger-v1"));
        Trigger->SetStringField(TEXT("session_id"), Session);
        Trigger->SetNumberField(TEXT("revision"), Revision);
        Trigger->SetStringField(TEXT("nonce"), FGuid::NewGuid().ToString(EGuidFormats::Digits));
        Trigger->SetStringField(TEXT("requested_at_utc"), FDateTime::UtcNow().ToIso8601());
        RoutePreview.Reset();
        PreviewMessage = WriteObjectFile(PreviewTriggerPath, Trigger) ?
            TEXT("正在检查当前场景的首视角和静态路线。不实飞、不录制。") : TEXT("无法请求预览，请检查会话目录。");
    }

    void FinishGeometry(bool Complete, const FString& Error)
    {
        if (!PendingGeometry.IsValid()) return;
        auto Response = Object();
        Response->SetStringField(TEXT("schema"), TEXT("manual-selection-geometry-response-v1"));
        Response->SetStringField(TEXT("session_id"), Session);
        Response->SetNumberField(TEXT("revision"), GeometryRevision);
        Response->SetStringField(TEXT("nonce"), LastGeometryNonce);
        Response->SetBoolField(TEXT("complete"), Complete);
        Response->SetBoolField(TEXT("streaming_complete"), Complete && PreviewStreaming.IsValid() && PreviewStreaming->IsStreamingCompleted());
        Response->SetArrayField(TEXT("segments"), GeometryRows);
        Response->SetStringField(TEXT("scope"), TEXT("loaded_scene_geometry_simple_and_complex_collision; no_flight_or_dynamics"));
        Response->SetBoolField(TEXT("flight_verified"), false);
        if (Error.IsEmpty()) Response->SetField(TEXT("error"), MakeShared<FJsonValueNull>());
        else Response->SetStringField(TEXT("error"), Error);
        if (!WriteObjectFile(GeometryResponsePath, Response))
            UE_LOG(LogManualSelection, Error, TEXT("Cannot persist geometry response: %s"), *GeometryResponsePath);
        PendingGeometry.Reset(); GeometryRows.Empty(); GeometryIndex = 0;
    }

    void ClearPreview()
    {
        if (PendingGeometry.IsValid()) FinishGeometry(false, TEXT("selection_changed"));
        RoutePreview.Reset(); PreviewMessage.Empty(); PreviewBounds.Init();
        if (PreviewStreamingActor.IsValid()) PreviewStreamingActor->Destroy();
        PreviewStreamingActor.Reset(); PreviewStreaming.Reset();
    }

    void StartGeometry(const FObject& Value)
    {
        if (PendingGeometry.IsValid()) FinishGeometry(false, TEXT("superseded_geometry_request"));
        PendingGeometry = Value; GeometryRows.Empty(); GeometryIndex = 0;
        GeometryStarted = FPlatformTime::Seconds();
        FString Schema, Owner;
        double RequestedRevision = -1.;
        const FValues* Segments = nullptr;
        Value->TryGetNumberField(TEXT("revision"), RequestedRevision);
        GeometryRevision = FMath::IsFinite(RequestedRevision) ? static_cast<int32>(FMath::Clamp(RequestedRevision, -1., 2147483646.)) : -1;
        if (!Value->TryGetStringField(TEXT("schema"), Schema) || Schema != TEXT("manual-selection-geometry-request-v1") ||
            !Value->TryGetStringField(TEXT("session_id"), Owner) || Owner != Session ||
            RequestedRevision != Revision || LastGeometryNonce.IsEmpty() || LastGeometryNonce.Len() > 64 ||
            State != TEXT("ready") || !SpawnHit.IsValid() ||
            !Value->TryGetArrayField(TEXT("segments"), Segments) || Segments->Num() < 1 || Segments->Num() > 2048)
        { FinishGeometry(false, TEXT("invalid_or_stale_geometry_request")); return; }
        FBox Bounds = PreviewBounds;
        for (const auto& SegmentValue : *Segments)
        {
            if (!SegmentValue.IsValid() || SegmentValue->Type != EJson::Object)
            { FinishGeometry(false, TEXT("invalid_geometry_segment")); return; }
            const FObject Segment = SegmentValue->AsObject();
            FVector Start, End; double Radius = -1.;
            if (!ReadVector(Segment, TEXT("start_world_ned_m"), Start) ||
                !ReadVector(Segment, TEXT("end_world_ned_m"), End) ||
                !Segment->TryGetNumberField(TEXT("radius_m"), Radius) || !FMath::IsFinite(Radius) || Radius < 0. || Radius > 3. ||
                FVector::Dist(Start, Center()) > 300. || FVector::Dist(End, Center()) > 300.)
            { FinishGeometry(false, TEXT("geometry_request_exceeds_bounded_range")); return; }
            Bounds += Start - FVector(Radius); Bounds += Start + FVector(Radius);
            Bounds += End - FVector(Radius); Bounds += End + FVector(Radius);
        }
        if (!Bounds.IsValid || Bounds.GetSize().GetMax() > 300.)
        { FinishGeometry(false, TEXT("geometry_request_exceeds_bounded_extent")); return; }
        PreviewBounds = Bounds;
        if (!PreviewStreamingActor.IsValid())
        {
            FActorSpawnParameters Spawn;
            Spawn.Name = MakeUniqueObjectName(World.Get(), AActor::StaticClass(), TEXT("ManualSelectionPreviewStreaming"));
            Spawn.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
            PreviewStreamingActor = World->SpawnActor<AActor>(AActor::StaticClass(), FVector::ZeroVector, FRotator::ZeroRotator, Spawn);
            if (!PreviewStreamingActor.IsValid()) { FinishGeometry(false, TEXT("preview_streaming_source_failed")); return; }
            auto* Root = NewObject<USceneComponent>(PreviewStreamingActor.Get());
            PreviewStreamingActor->AddInstanceComponent(Root); PreviewStreamingActor->SetRootComponent(Root); Root->RegisterComponent();
            PreviewStreaming = NewObject<UWorldPartitionStreamingSourceComponent>(PreviewStreamingActor.Get());
            PreviewStreamingActor->AddInstanceComponent(PreviewStreaming.Get()); PreviewStreaming->RegisterComponent();
            PreviewStreaming->TargetState = EStreamingSourceTargetState::Activated;
        }
        // Keep all queried geometry loaded for this revision, including earlier
        // chunks of the final route. A bounded sphere covers every full segment,
        // not just the observer camera or a set of unverified endpoint cells.
        PreviewStreamingActor->SetActorLocation(Ue(PreviewBounds.GetCenter()));
        FStreamingSourceShape Shape;
        Shape.bUseGridLoadingRange = false;
        Shape.Radius = (PreviewBounds.GetExtent().Size() + 5.) * Scale();
        PreviewStreaming->Shapes = {Shape};
        PreviewStreaming->EnableStreamingSource();
        RefreshStreaming();
    }

    void ProcessGeometry()
    {
        if (!PendingGeometry.IsValid()) return;
        if (GeometryRevision != Revision || State != TEXT("ready"))
        { FinishGeometry(false, TEXT("selection_changed")); return; }
        if (!PreviewStreaming.IsValid()) { FinishGeometry(false, TEXT("missing_preview_streaming_source")); return; }
        if (FPlatformTime::Seconds() - GeometryStarted > 30.)
        { FinishGeometry(false, TEXT("geometry_streaming_or_query_timeout")); return; }
        RefreshStreaming();
        if (!PreviewStreaming->IsStreamingCompleted()) return;
        const FValues& Segments = PendingGeometry->GetArrayField(TEXT("segments"));
        const int32 EndIndex = FMath::Min(GeometryIndex + 64, Segments.Num());
        for (; GeometryIndex < EndIndex; ++GeometryIndex)
        {
            const FObject Segment = Segments[GeometryIndex]->AsObject();
            FVector Start, End;
            ReadVector(Segment, TEXT("start_world_ned_m"), Start); ReadVector(Segment, TEXT("end_world_ned_m"), End);
            const double Radius = Segment->GetNumberField(TEXT("radius_m"));
            FString Purpose;
            Segment->TryGetStringField(TEXT("purpose"), Purpose);
            const bool ViewRay = Purpose == TEXT("landmark_view") && Radius == 0.;
            FHitResult Nearest(ForceInit); bool Found = false;
            FValues ViewTraces;
            for (bool Complex : {false, true})
            {
                FCollisionQueryParams Query = PreviewParams(Complex);
                if (ViewRay) OpticalParams(Query);
                FHitResult Hit(ForceInit);
                const bool Blocked = Radius > 0. ? World->SweepSingleByChannel(Hit, Ue(Start), Ue(End), FQuat::Identity,
                    ECC_Pawn, FCollisionShape::MakeSphere(Radius * Scale()), Query) :
                    World->LineTraceSingleByChannel(Hit, Ue(Start), Ue(End), ViewRay ? ECC_Visibility : ECC_Pawn, Query);
                if (ViewRay)
                {
                    auto T = Object();
                    T->SetBoolField(TEXT("complex"), Complex);
                    T->SetBoolField(TEXT("blocking_hit"), Blocked);
                    T->SetBoolField(TEXT("start_penetrating"), Blocked && Hit.bStartPenetrating);
                    T->SetNumberField(TEXT("hit_item"), Blocked ? Hit.Item : INDEX_NONE);
                    T->SetStringField(TEXT("component_path"), Blocked && Hit.GetComponent() ? Hit.GetComponent()->GetPathName() : TEXT(""));
                    if (Blocked) SetVector(T, TEXT("impact_world_ned_m"), Ned(Hit.ImpactPoint));
                    ViewTraces.Add(MakeShared<FJsonValueObject>(T));
                }
                if (Blocked && (!Found || Hit.Time < Nearest.Time || Hit.bStartPenetrating)) Nearest = Hit;
                Found |= Blocked;
            }
            auto Row = Object();
            Row->SetBoolField(TEXT("blocked"), Found); Row->SetBoolField(TEXT("start_penetrating"), Found && Nearest.bStartPenetrating);
            Row->SetNumberField(TEXT("trace_fraction"), Found ? Nearest.Time : 1.);
            if (ViewRay)
            {
                Row->SetStringField(TEXT("channel"), TEXT("Visibility"));
                Row->SetArrayField(TEXT("traces"), ViewTraces);
                Row->SetNumberField(TEXT("hit_item"), Found ? Nearest.Item : INDEX_NONE);
            }
            if (Found)
            {
                SetVector(Row, TEXT("hit_position_world_ned_m"), Ned(Nearest.ImpactPoint));
                SetVector(Row, TEXT("hit_normal_world_ned"), FVector(Nearest.ImpactNormal.X, Nearest.ImpactNormal.Y, -Nearest.ImpactNormal.Z));
                Row->SetStringField(TEXT("actor_name"), Nearest.GetActor() ? Nearest.GetActor()->GetName() : TEXT(""));
                Row->SetStringField(TEXT("component_path"), Nearest.GetComponent() ? Nearest.GetComponent()->GetPathName() : TEXT(""));
            }
            else
            {
                Row->SetField(TEXT("hit_position_world_ned_m"), MakeShared<FJsonValueNull>());
                Row->SetField(TEXT("hit_normal_world_ned"), MakeShared<FJsonValueNull>());
                Row->SetStringField(TEXT("actor_name"), TEXT("")); Row->SetStringField(TEXT("component_path"), TEXT(""));
            }
            GeometryRows.Add(MakeShared<FJsonValueObject>(Row));
        }
        if (GeometryIndex == Segments.Num()) FinishGeometry(true, TEXT(""));
    }

    void PollPreviewBridge()
    {
        ProcessGeometry();
        const double Now = FPlatformTime::Seconds();
        if (Now - LastBridgePoll < .1) return;
        LastBridgePoll = Now;
        FObject Saved; FString SavedOwner; const FValues* SavedRows = nullptr;
        if (ReadObjectFile(FPaths::Combine(FPaths::GetPath(Output), TEXT("saved-configurations.json")), Saved) &&
            Saved->TryGetStringField(TEXT("session_id"),SavedOwner) && SavedOwner == Session &&
            Saved->TryGetArrayField(TEXT("items"),SavedRows))
        {
            TArray<FString> Lines;
            for (const auto& Value : *SavedRows)
            {
                const auto Item = Value->AsObject(); FString Target, Kind; double Number;
                if (Item.IsValid() && Item->TryGetStringField(TEXT("landmark_name"),Target) &&
                    Item->TryGetStringField(TEXT("formation"),Kind) && Item->TryGetNumberField(TEXT("drone_count"),Number))
                    Lines.Add(Target + TEXT(" · ") + VariantLabel({Kind,static_cast<int32>(Number)}));
            }
            SavedCount = Lines.Num();
            SavedSummary = FString::Printf(TEXT("本次已保存 %d 个配置：\n"),SavedCount) + FString::Join(Lines,TEXT("\n"));
        }
        if (SavePending)
        {
            FObject Response; FString Schema, Owner, Nonce, Status;
            double ResponseRevision = -1.;
            if (ReadObjectFile(FPaths::Combine(FPaths::GetPath(Output), TEXT("save-exit-response.json")), Response, 16384) &&
                Response->TryGetStringField(TEXT("schema"), Schema) && Schema == TEXT("manual-selection-save-exit-response-v1") &&
                Response->TryGetStringField(TEXT("session_id"), Owner) && Owner == Session &&
                Response->TryGetStringField(TEXT("nonce"), Nonce) && Nonce == SaveNonce &&
                Response->TryGetNumberField(TEXT("revision"), ResponseRevision) && ResponseRevision == Revision &&
                Response->TryGetStringField(TEXT("status"), Status) && (Status == TEXT("error") || Status == TEXT("saved")))
            {
                SavePending = false;
                Response->TryGetStringField(TEXT("message"), Message);
                if (SiteMode && Status == TEXT("error")) { State = TEXT("editing"); Preflight.Reset(); }
                if (!SiteMode && Status == TEXT("saved")) { ++SaveIndex; SaveNextVariant(); }
                else { SaveQueue.Empty(); NextLandmarkAfterSave = false; Write(); }
            }
            return;
        }
        if (SiteMode) { ApplyPendingSiteName(); return; }
        FObject Validation; FString ValidationNonce, ValidationOwner, ValidationSchema;
        double ValidationRevision = -1.;
        if (ReadObjectFile(FPaths::Combine(FPaths::GetPath(Output), TEXT("validation-trigger.json")), Validation, 4096) &&
            Validation->TryGetStringField(TEXT("schema"), ValidationSchema) && ValidationSchema == TEXT("manual-selection-validation-trigger-v1") &&
            Validation->TryGetStringField(TEXT("session_id"), ValidationOwner) && ValidationOwner == Session &&
            Validation->TryGetNumberField(TEXT("revision"), ValidationRevision) && ValidationRevision == Revision &&
            Validation->TryGetStringField(TEXT("nonce"), ValidationNonce) && !ValidationNonce.IsEmpty() && ValidationNonce.Len() <= 64 &&
            ValidationNonce != LastValidationNonce)
        {
            LastValidationNonce = ValidationNonce;
            Validate();
        }
        FObject Input; FString Nonce;
        if (FPaths::FileExists(GeometryRequestPath) && ReadObjectFile(GeometryRequestPath, Input) &&
            Input->TryGetStringField(TEXT("nonce"), Nonce) && Nonce != LastGeometryNonce)
        {
            if (PendingGeometry.IsValid()) FinishGeometry(false, TEXT("superseded_geometry_request"));
            LastGeometryNonce = Nonce;
            StartGeometry(Input);
        }
        FObject Preview; FString Owner, Schema, Status;
        double PreviewRevision = -1.;
        if (FPaths::FileExists(RoutePreviewPath) && ReadObjectFile(RoutePreviewPath, Preview) &&
            Preview->TryGetStringField(TEXT("schema"), Schema) && Schema == TEXT("manual-selection-route-preview-v1") &&
            Preview->TryGetStringField(TEXT("session_id"), Owner) && Owner == Session &&
            Preview->TryGetNumberField(TEXT("revision"), PreviewRevision) && PreviewRevision == Revision &&
            Preview->TryGetStringField(TEXT("status"), Status))
        {
            FString Mode, Startup, Route;
            bool StaticGeometry = false, Flight = true, Video = true;
            const bool Light = Preview->TryGetStringField(TEXT("preview_mode"), Mode) && Mode == TEXT("lightweight_static_preflight");
            const bool Passed = Light && Status == TEXT("ready") &&
                Preview->TryGetStringField(TEXT("startup_status"), Startup) && Startup == TEXT("pass") &&
                Preview->TryGetStringField(TEXT("route_status"), Route) && Route == TEXT("pass") &&
                Preview->TryGetBoolField(TEXT("static_geometry_verified"), StaticGeometry) && StaticGeometry &&
                Preview->TryGetBoolField(TEXT("flight_verified"), Flight) && !Flight &&
                Preview->TryGetBoolField(TEXT("video_verified"), Video) && !Video;
            RoutePreview = Passed ? Preview : nullptr;
            if (Light)
            {
                Preview->TryGetStringField(TEXT("message"), PreviewMessage);
                if (Passed) PreviewMessage += TEXT("\n静态计划：白色为整队中心，彩色为各机；不是实飞轨迹。");
            }
            else PreviewMessage = TEXT("旧版预览结果无效，请重新运行轻量预检。");
        }
    }

    void DrawPreviewPath(const FValues& Points, const FColor& Color, float Width)
    {
        if (Points.Num() < 2 || Points.Num() > 20000) return;
        FVector Previous; bool HavePrevious = false;
        for (const auto& Value : Points)
        {
            if (!Value.IsValid() || Value->Type != EJson::Array || Value->AsArray().Num() != 3) return;
            const FValues& P = Value->AsArray();
            for (const auto& Coordinate : P) if (!Coordinate.IsValid() || Coordinate->Type != EJson::Number) return;
            const FVector Current(P[0]->AsNumber(), P[1]->AsNumber(), P[2]->AsNumber());
            if (!Finite(Current) || FVector::Dist(Current, Center()) > 300.) return;
            if (HavePrevious) DrawDebugLine(World.Get(), Ue(Previous), Ue(Current), Color, false, 0., 0, Width);
            Previous = Current; HavePrevious = true;
        }
    }

    void DrawRoutePreview()
    {
        if (!RoutePreview.IsValid() || State != TEXT("ready")) return;
        const FValues* CenterRoute = nullptr;
        if (RoutePreview->TryGetArrayField(TEXT("center_route_world_ned_m"), CenterRoute)) DrawPreviewPath(*CenterRoute, FColor::White, 4.f);
        const FObject* Vehicles = nullptr;
        const FColor Colors[] = {FColor::Cyan, FColor::Orange, FColor::Magenta, FColor::Green, FColor::Blue};
        if (RoutePreview->TryGetObjectField(TEXT("vehicle_paths"), Vehicles))
        {
            int32 Index = 0;
            for (const auto& Entry : (*Vehicles)->Values)
                if (Entry.Value.IsValid() && Entry.Value->Type == EJson::Array)
                    DrawPreviewPath(Entry.Value->AsArray(), Colors[Index++ % 5], 2.f);
        }
    }

    void Write()
    {
        if (!SimMode.IsValid()) return;
        Result = Object();
        Result->SetStringField(TEXT("schema"), TEXT("manual-selection-ue-result-v1"));
        Result->SetStringField(TEXT("session_id"), Session); Result->SetStringField(TEXT("scene_id"), Scene);
        if (SiteMode)
        {
            Result->SetStringField(TEXT("mode"),TEXT("site_auto"));
            Result->SetStringField(TEXT("map_asset"), World->GetOutermost()->GetName());
            if (AppliedNameRevision >= 0 && AppliedNameRevision == Revision-1)
                Result->SetNumberField(TEXT("name_applied_from_revision"),AppliedNameRevision);
        }
        Result->SetNumberField(TEXT("revision"), Revision); Result->SetStringField(TEXT("state"), State);
        Result->SetStringField(TEXT("message"), Message); Result->SetStringField(TEXT("measured_at_utc"), FDateTime::UtcNow().ToIso8601());
        auto Frame = Object();
        SetVector(Frame,TEXT("origin_ue_cm"),SimMode->getGlobalNedTransform().getGlobalOffset());
        Frame->SetNumberField(TEXT("world_to_meters"),Scale());
        SetVector(Frame,TEXT("world_origin_location_ue"),FVector(World->OriginLocation));
        Result->SetObjectField(TEXT("coordinate_frame"),Frame);
        if (SpawnHit.IsValid())
        {
            auto Spawn = Object(); Spawn->SetObjectField(TEXT("support_hit"),SpawnHit);
            SetVector(Spawn,TEXT("center_world_ned_m"),Center());
            if (!SiteMode) { Spawn->SetStringField(TEXT("formation"),Formation); Spawn->SetNumberField(TEXT("drone_count"),Count); } Spawn->SetNumberField(TEXT("heading_degrees"),Heading);
            Spawn->SetNumberField(TEXT("height_above_support_m"),Height); Result->SetObjectField(TEXT("spawn"),Spawn);
        }
        if (LandmarkHit.IsValid())
        {
            auto Landmark = Object();
            // Don't trim a forbidden control into a seemingly valid live draft.
            Landmark->SetStringField(TEXT("name_en"),ValidLandmarkName(Name) ? Name.TrimStartAndEnd() : Name);
            Landmark->SetObjectField(TEXT("hit_record"),LandmarkHit); Landmark->SetArrayField(TEXT("surface_samples"),SurfaceSamples);
            if (SiteMode && InstanceBounds.IsValid()) Landmark->SetObjectField(TEXT("instance_bounds"),InstanceBounds);
            if (Geometry.IsValid()) Landmark->SetObjectField(TEXT("geometry_3d"),Geometry);
            Result->SetObjectField(TEXT("landmark"),Landmark);
        }
        if (ApproachHit.IsValid())
        {
            auto Approach = Object(); Approach->SetObjectField(TEXT("hit_record"),ApproachHit);
            SetVector(Approach,TEXT("world_ned_m"),ApproachSurface);
            Approach->SetNumberField(TEXT("heading_degrees"), ApproachYaw());
            Approach->SetStringField(TEXT("role"),TEXT("support_surface_xy_not_flight_altitude")); Result->SetObjectField(TEXT("approach"),Approach);
        }
        if (Preflight.IsValid()) Result->SetObjectField(TEXT("preflight"),Preflight);
        FString Text; FJsonSerializer::Serialize(Result.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
        const FString Temporary = Output + TEXT(".tmp");
        if (!FFileHelper::SaveStringToFile(Text,*Temporary,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) ||
            !IFileManager::Get().Move(*Output,*Temporary,true,true,false,true))
        {
            Message = TEXT("无法保存选点结果，请检查会话目录。 ");
            UE_LOG(LogManualSelection, Error, TEXT("Cannot persist selection: %s"),*Output);
        }
        Dirty = false; LastWrite = FPlatformTime::Seconds();
    }
    void Cancel()
    {
        if (Finished) return;
        ++Revision; State = TEXT("cancelled"); Message = TEXT("本次选点已取消。"); Write();
        // Unregister the input preprocessor outside its own event dispatch.
        Finished = true;
    }
    void Cleanup()
    {
        ClearPreview();
        Held.Empty(); Dragging = false;
        if (FSlateApplication::IsInitialized()) FSlateApplication::Get().UnregisterInputPreProcessor(SharedThis(this));
        if (World.IsValid() && World->GetGameViewport() && Hud.IsValid()) World->GetGameViewport()->RemoveViewportWidgetContent(Hud.ToSharedRef());
        if (Controller.IsValid())
        {
            if (OldView.IsValid()) Controller->SetViewTarget(OldView.Get());
            Controller->bShowMouseCursor = OldCursor;
            Controller->SetInputMode(FInputModeGameOnly());
        }
        if (Camera.IsValid()) Camera->Destroy();
        Hud.Reset(); Panel.Reset(); NameBox.Reset(); Active = false;
    }
    bool Update(float Dt)
    {
        if (Finished) { if (Active) Cleanup(); return true; }
        if (!Active) { TryActivate(); return true; }
        if (!World.IsValid() || !SimMode.IsValid() || !Controller.IsValid() || !Camera.IsValid()) { Finished = true; Cleanup(); return true; }
        if (!FSlateApplication::Get().IsActive() || HasTextFocus()) { Held.Empty(); Dragging = false; }
        const double Speed = (Held.Contains(EKeys::LeftShift) || Held.Contains(EKeys::RightShift)) ? 20. : 5.;
        FVector Movement = FVector::ZeroVector;
        const FRotationMatrix Rotation(CameraRotation);
        if (Held.Contains(EKeys::W)) Movement += Rotation.GetUnitAxis(EAxis::X);
        if (Held.Contains(EKeys::S)) Movement -= Rotation.GetUnitAxis(EAxis::X);
        if (Held.Contains(EKeys::D)) Movement += Rotation.GetUnitAxis(EAxis::Y);
        if (Held.Contains(EKeys::A)) Movement -= Rotation.GetUnitAxis(EAxis::Y);
        if (Held.Contains(EKeys::E)) Movement += FVector::UpVector;
        if (Held.Contains(EKeys::Q)) Movement -= FVector::UpVector;
        CameraPos += Movement.GetClampedToMaxSize(1.) * Scale() * Speed * FMath::Clamp(Dt,0.f,.1f);
        Camera->SetActorLocationAndRotation(CameraPos,CameraRotation);
        RefreshStreaming();
        PollPreviewBridge();
        Controller->SetViewTarget(Camera.Get());
        // Paused camera manager must observe our real-time observer transform.
        Controller->PlayerCameraManager->UpdateCamera(FMath::Max(Dt,.001f));
        if (SpawnHit.IsValid())
        {
            if (!SiteMode) for (const FVector& Offset : Offsets(Heading)) DrawDebugSphere(World.Get(),Ue(Center()+Offset),.6*Scale(),12,FColor::Cyan,false,0,0,1.5);
            DrawDebugDirectionalArrow(World.Get(),Ue(Center()),Ue(Center()+FVector(FMath::Cos(FMath::DegreesToRadians(Heading))*3.,FMath::Sin(FMath::DegreesToRadians(Heading))*3.,0)),Scale()*.4,FColor::Cyan,false,0,0,3.);
        }
        if (LandmarkHit.IsValid()) DrawDebugSphere(World.Get(),Ue(LandmarkPoint),.18*Scale(),12,FColor::Yellow,false,0,0,2.);
        if (ApproachHit.IsValid())
        {
            const FVector Tail = Ue(ApproachSurface) + FVector::UpVector * (.12 * Scale());
            const FVector Tip = Tail + FRotator(0., ApproachYaw(), 0.).Vector() * (1.4 * Scale());
            DrawDebugSphere(World.Get(), Tail, .10*Scale(), 10, FColor::Green, false, 0, 0, 2.);
            DrawDebugDirectionalArrow(World.Get(), Tail, Tip, .38*Scale(), FColor::Green, false, 0, 0, 3.);
        }
        DrawRoutePreview();
        if (Dirty && FPlatformTime::Seconds()-LastWrite>.1) Write();
        return true;
    }
};
}

class FManualSceneSelectionModule : public IModuleInterface
{
    FDelegateHandle HarborGame, HarborEditor;
    FScenePopulationPolicy PopulationPolicy;
    TSharedPtr<FSelection> Selection;
    TSharedPtr<FCaptureStreaming> CaptureStreaming;
    FTSTicker::FDelegateHandle Handle;
public:
    void StartupModule() override
    {
        HarborGame = FWorldDelegates::OnWorldInitializedActors.AddLambda([](const FActorsInitializedParams& P) { PlaceHarborBoats(P.World); });
        HarborEditor = FWorldDelegates::OnPostWorldInitialization.AddLambda([](UWorld* W, const UWorld::InitializationValues) {
            if (W && W->WorldType == EWorldType::Editor) PlaceHarborBoats(W);
        });
        PopulationPolicy.Startup();
        FString RequestPath;
        if (FParse::Value(FCommandLine::Get(),TEXT("CaptureStreamingRequest="),RequestPath))
        {
            CaptureStreaming = MakeShared<FCaptureStreaming>();
            if (!CaptureStreaming->Read(RequestPath))
            { UE_LOG(LogManualSelection,Error,TEXT("Invalid capture streaming request")); CaptureStreaming.Reset(); return; }
            Handle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda(
                [this](float Dt){return CaptureStreaming.IsValid() && CaptureStreaming->Update(Dt);}));
            return;
        }
        if (!FParse::Value(FCommandLine::Get(),TEXT("ManualSelectionRequest="),RequestPath)) return;
        Selection = MakeShared<FSelection>();
        if (!Selection->Read(RequestPath))
        {
            UE_LOG(LogManualSelection,Error,TEXT("Invalid manual selection request: %s"),*RequestPath);
            Selection.Reset(); return;
        }
        Handle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([this](float Dt){return Selection.IsValid() && Selection->Update(Dt);}));
    }
    void ShutdownModule() override
    {
        FWorldDelegates::OnWorldInitializedActors.Remove(HarborGame);
        FWorldDelegates::OnPostWorldInitialization.Remove(HarborEditor);
        PopulationPolicy.Shutdown();
        FTSTicker::GetCoreTicker().RemoveTicker(Handle);
        if (Selection.IsValid()) Selection->Cleanup();
        if (CaptureStreaming.IsValid()) CaptureStreaming->Cleanup();
        CaptureStreaming.Reset();
        Selection.Reset();
    }
};

IMPLEMENT_MODULE(FManualSceneSelectionModule, ManualSceneSelection)
