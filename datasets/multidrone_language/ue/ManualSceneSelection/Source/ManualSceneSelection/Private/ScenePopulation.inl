// Included in the selection module's anonymous namespace. The collector and
// native picker share this policy; never destroy live Mass/Chaos entities.
const TCHAR* MovingSpawnerClasses[] = {
    TEXT("/Game/AI/AgentConfig/BP_MassCrowdSpawner.BP_MassCrowdSpawner_C"),
    TEXT("/Game/AI/Traffic/Spawners/BP_MassTrafficVehicleSpawner.BP_MassTrafficVehicleSpawner_C"),
    TEXT("/Game/AI/Traffic/Spawners/BP_MassTrafficTrailerSpawner.BP_MassTrafficTrailerSpawner_C")
};

bool PopulationPolicyEnabled()
{
    return FParse::Param(FCommandLine::Get(), TEXT("CollectionPopulation"));
}

void DisableMovingSpawner(UObject* Actor)
{
    if (!Actor) return;
    const FString Path = Actor->GetClass()->GetPathName();
    bool Moving = false;
    for (const TCHAR* Class : MovingSpawnerClasses) Moving |= Path == Class;
    if (!Moving) return;
    if (auto* Property = FindFProperty<FBoolProperty>(Actor->GetClass(), TEXT("bAutoSpawnOnBeginPlay")))
        Property->SetPropertyValue_InContainer(Actor, false);
    if (auto* Property = FindFProperty<FFloatProperty>(Actor->GetClass(), TEXT("SpawningCountScale")))
        Property->SetPropertyValue_InContainer(Actor, 0.f);
    if (auto* Property = FindFProperty<FIntProperty>(Actor->GetClass(), TEXT("Count")))
        Property->SetPropertyValue_InContainer(Actor, 0);
    UE_LOG(LogManualSelection, Log, TEXT("Collection population: disabled moving spawner %s (before BeginPlay=%d)"),
        *Actor->GetPathName(), !Cast<AActor>(Actor) || !Cast<AActor>(Actor)->HasActorBegunPlay());
}

FObject ReadScenePopulation(UWorld* World, const FVector& Center, double Radius)
{
    auto Result = Object();
    Result->SetStringField(TEXT("schema"), TEXT("scene-population-v1"));
    Result->SetStringField(TEXT("policy"), TEXT("static_parked_no_moving_population_v1"));
    Result->SetBoolField(TEXT("pass"), false);
    Result->SetBoolField(TEXT("fixed_seed"), FApp::bUseFixedSeed);
    Result->SetBoolField(TEXT("startup_policy_enabled"), PopulationPolicyEnabled());
    SetVector(Result, TEXT("center_ue_cm"), Center);
    Result->SetNumberField(TEXT("radius_ue_cm"), Radius);
    Result->SetStringField(TEXT("scope"), TEXT("Mass population poses in selection region; authored static meshes remain unchanged"));
    if (!World || !World->IsGameWorld() || !Finite(Center) || !FMath::IsFinite(Radius) || Radius <= 0. || Radius > 40000.)
    { Result->SetStringField(TEXT("error"), TEXT("Invalid world or population region")); return Result; }
    auto* Subsystem = World->GetSubsystem<UMassEntitySubsystem>();
    if (!Subsystem || Subsystem->GetMutableEntityManager().IsProcessing())
    { Result->SetStringField(TEXT("error"), TEXT("Mass population not ready for inspection")); return Result; }
    struct FCategory { const TCHAR* Name; const TCHAR* Tag; UScriptStruct* Type = nullptr; int32 Count = 0; int32 LocalCount = 0; };
    FCategory Categories[] = {
        {TEXT("parked"), TEXT("/Script/MassTraffic.MassTrafficParkedVehicleTag")},
        {TEXT("traffic"), TEXT("/Script/MassTraffic.MassTrafficVehicleTag")},
        {TEXT("trailers"), TEXT("/Script/MassTraffic.MassTrafficVehicleTrailerTag")},
        {TEXT("disturbed"), TEXT("/Script/MassTraffic.MassTrafficDisturbedVehicleTag")},
        {TEXT("pedestrians"), TEXT("/Script/MassCrowd.MassCrowdTag")}
    };
    for (auto& Category : Categories)
    {
        Category.Type = FindObject<UScriptStruct>(nullptr, Category.Tag);
        if (!Category.Type)
        { Result->SetStringField(TEXT("error"), FString(TEXT("Missing population tag: ")) + Category.Tag); return Result; }
    }
    auto& Manager = Subsystem->GetMutableEntityManager();
    FMassEntityQuery Query(Manager.AsShared());
    Query.AddRequirement<FTransformFragment>(EMassFragmentAccess::ReadOnly);
    auto Context = Manager.CreateExecutionContext(0.f);
    FValues Rows;
    bool Valid = true;
    Query.ForEachEntityChunk(Context, [&](FMassExecutionContext& Chunk)
    {
        const auto Transforms = Chunk.GetFragmentView<FTransformFragment>();
        for (auto& Category : Categories)
        {
            if (!Chunk.DoesArchetypeHaveTag(Category.Type)) continue;
            Category.Count += Transforms.Num();
            for (const auto& Fragment : Transforms)
            {
                const FTransform& Transform = Fragment.GetTransform();
                const FVector Position = Transform.GetLocation();
                if (!Finite(Position) || Transform.ContainsNaN()) { Valid = false; continue; }
                // The same world-space region is used after reload, independent
                // of the spectator camera and its current World Partition cells.
                if (FVector::DistSquared(Position, Center) > Radius * Radius) continue;
                ++Category.LocalCount;
                auto Row = Object();
                Row->SetStringField(TEXT("kind"), Category.Name);
                SetVector(Row, TEXT("position_ue_cm"), Position);
                const FQuat Q = Transform.GetRotation();
                Row->SetArrayField(TEXT("orientation_xyzw"), {MakeShared<FJsonValueNumber>(Q.X),
                    MakeShared<FJsonValueNumber>(Q.Y), MakeShared<FJsonValueNumber>(Q.Z), MakeShared<FJsonValueNumber>(Q.W)});
                SetVector(Row, TEXT("scale"), Transform.GetScale3D());
                Rows.Add(MakeShared<FJsonValueObject>(Row));
            }
        }
    });
    auto Counts = Object(), LocalCounts = Object();
    bool MovingAbsent = true;
    for (const auto& Category : Categories)
    {
        Counts->SetNumberField(Category.Name, Category.Count);
        LocalCounts->SetNumberField(Category.Name, Category.LocalCount);
        if (FString(Category.Name) != TEXT("parked") && Category.Count != 0) MovingAbsent = false;
    }
    Result->SetObjectField(TEXT("global_counts"), Counts);
    Result->SetObjectField(TEXT("region_counts"), LocalCounts);
    Result->SetArrayField(TEXT("entities"), Rows);
    Result->SetBoolField(TEXT("moving_population_absent"), MovingAbsent);
    const bool Passed = Valid && MovingAbsent && FApp::bUseFixedSeed && PopulationPolicyEnabled();
    Result->SetBoolField(TEXT("pass"), Passed);
    if (!Passed) Result->SetStringField(TEXT("error"), TEXT("Moving population remains, invalid transforms, or startup policy not enabled"));
    return Result;
}

class FScenePopulationPolicy
{
    FDelegateHandle PostWorld, ActorsInitialized;
    TUniquePtr<FAutoConsoleCommandWithWorldAndArgs> Census;
public:
    void Startup()
    {
        if (!PopulationPolicyEnabled()) return;
        PostWorld = FWorldDelegates::OnPostWorldInitialization.AddLambda([](UWorld* World, const UWorld::InitializationValues)
        {
            if (!World || !World->IsGameWorld()) return;
            // Set defaults before any spawner BeginPlay, including instances
            // streamed later. Parked spawner classes are intentionally untouched.
            for (const TCHAR* Path : MovingSpawnerClasses)
                if (UClass* Class = LoadClass<AActor>(nullptr, Path)) DisableMovingSpawner(Class->GetDefaultObject());
        });
        ActorsInitialized = FWorldDelegates::OnWorldInitializedActors.AddLambda([](const FActorsInitializedParams& Params)
        {
            if (!Params.World || !Params.World->IsGameWorld()) return;
            // Map instances may serialize an override of the class default.
            for (TActorIterator<AActor> It(Params.World); It; ++It) DisableMovingSpawner(*It);
        });
        Census = MakeUnique<FAutoConsoleCommandWithWorldAndArgs>(TEXT("Collection.PopulationSnapshot"),
            TEXT("Write measured population to a nonce-scoped request result"),
            FConsoleCommandWithWorldAndArgsDelegate::CreateLambda([](const TArray<FString>& Args, UWorld* World)
        {
            FObject Request; FVector Center; double Radius; FString Output, Nonce;
            if (Args.Num() != 1 || !ReadObjectFile(Args[0], Request) ||
                !ReadVector(Request, TEXT("center_ue_cm"), Center) || !Request->TryGetNumberField(TEXT("radius_ue_cm"), Radius) ||
                !Request->TryGetStringField(TEXT("result_path"), Output) || FPaths::IsRelative(Output) ||
                !Request->TryGetStringField(TEXT("nonce"), Nonce)) return;
            auto Result = ReadScenePopulation(World, Center, Radius);
            Result->SetStringField(TEXT("nonce"), Nonce);
            WriteObjectFile(Output, Result);
        }));
    }
    void Shutdown()
    {
        FWorldDelegates::OnPostWorldInitialization.Remove(PostWorld);
        FWorldDelegates::OnWorldInitializedActors.Remove(ActorsInitialized);
        Census.Reset();
    }
};
