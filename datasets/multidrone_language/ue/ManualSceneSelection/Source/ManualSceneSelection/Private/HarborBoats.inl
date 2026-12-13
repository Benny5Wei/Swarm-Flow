// Static set dressing for the authored CitySample piers. No ticks, spawners,
// camera dependencies or physics simulation. One shared mesh per world.
struct FHarborBerth { const TCHAR* Dock; double X, Y, Z, Yaw, Scale; };
static constexpr FHarborBerth HarborBerths[] = {
#include "HarborBerths.inl"
};
static_assert(UE_ARRAY_COUNT(HarborBerths) == 36);

static UStaticMesh* BuildHarborLaunch()
{
    UMaterialInterface* Paint = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
    if (!Paint) return nullptr;
    auto* Mesh = NewObject<UStaticMesh>(GetTransientPackage(), NAME_None, RF_Transient);
    FMeshDescription Desc;
    FStaticMeshAttributes(Desc).Register();
    FMeshDescriptionBuilder B;
    B.SetMeshDescription(&Desc); B.SetNumUVLayers(1);
    const FLinearColor Colors[] = {{.024f,.104f,.17f}, {.71f,.20f,.042f}, {.81f,.78f,.68f}, {.035f,.095f,.12f}, {.16f,.11f,.069f}, {.026f,.030f,.031f}};
    TArray<FPolygonGroupID> Groups;
    for (int I=0; I<UE_ARRAY_COUNT(Colors); ++I)
    {
        const FName Name(*FString::Printf(TEXT("Paint%d"), I));
        auto* Mat = UMaterialInstanceDynamic::Create(Paint, Mesh);
        Mat->SetVectorParameterValue(TEXT("Color"), Colors[I]);
        Mesh->GetStaticMaterials().Emplace(Mat, Name, Name);
        Groups.Add(B.AppendPolygonGroup(Name));
    }
    auto Tri = [&](FVector A, FVector C, FVector D, const FVector& Inside, int M) {
        FVector N = FVector::CrossProduct(D-A, C-A).GetSafeNormal();
        if (N.IsNearlyZero()) return;
        if (FVector::DotProduct(N, A-Inside)<0) { Swap(C,D); N=-N; }
        const FVector Tangent=(C-A).GetSafeNormal();
        auto Corner = [&](const FVector& P) {
            auto ID=B.AppendInstance(B.AppendVertex(P)); B.SetInstanceTangentSpace(ID,N,Tangent,1); return ID;
        };
        B.AppendTriangle(Corner(A), Corner(C), Corner(D), Groups[M]);
    };
    auto Quad = [&](FVector A,FVector C,FVector D,FVector E,const FVector& Inside,int M) {
        Tri(A,C,D,Inside,M); Tri(A,D,E,Inside,M);
    };
    auto Box = [&](FVector O,FVector Half,int M) {
        FVector V[8];
        for(int I=0;I<8;++I) V[I]=O+FVector(I&1?Half.X:-Half.X,I&2?Half.Y:-Half.Y,I&4?Half.Z:-Half.Z);
        for (int Axis=0;Axis<3;++Axis) for(int Side=0;Side<2;++Side) {
            int I=Side<<Axis, J=1<<((Axis+1)%3), K=1<<((Axis+2)%3);
            Quad(V[I],V[I^J],V[I^J^K],V[I^K],O,M);
        }
    };
    // Keel, flared hull, rubbing strake and foredeck. Origin = waterline.
    const double X[]={-540.,-335.,85.,330.,485.,560.}, W[]={117.,163.,167.,133.,71.,4.};
    FVector Rings[6][6];
    for (int I=0;I<6;++I) {
        const double Sheer=I>=4?14.*(I-3):0.;
        for(int J=0;J<6;++J) {
            const int Side=J<3?-1:1, Level=J<3?J:5-J;
            Rings[I][J]=FVector(X[I],Side*W[I]*(Level==0?.55:Level==1?.96:1.),
                                 (Level==0?-65.:Level==1?56.:75.)+Sheer);
        }
        if (I) for(int J=0;J<6;++J) {
            const int K=(J+1)%6;
            Quad(Rings[I-1][J],Rings[I][J],Rings[I][K],Rings[I-1][K],FVector(0,0,0), J==2?4:(J==1||J==3?1:0));
        }
    }
    for(int I : {0,5}) for(int J=1;J<5;++J) Tri(Rings[I][0],Rings[I][J],Rings[I][J+1],FVector::ZeroVector,0);
    Box({-24,0,146},{182,112,71},2); // wheelhouse
    for(int S : {-1,1}) {
        for(int K=0;K<4;++K) Box({-153.+K*82,S*113.,167},{34,2,32},3);
        for(int K=0;K<2;++K) Box({S*182.-24.,K*102.-51.,168},{2,44,31},3);
        for(int K=0;K<3;++K) Box({-285.+K*170,S*166.,56},{11,7,29},5); // hanging fenders
        for(int K=0;K<3;++K) Box({-482.+K*110,S*125.,104},{3,3,29},2);
        Box({-372,S*125.,133},{113,3,3},2);
    }
    Box({-24,0,222},{196,123,7},2); // passenger saloon roof
    // Raised pilothouse: keep the keel at the authored waterline, with the
    // bridge selectable above CitySample's invisible z=0 GroundCollisionCube.
    Box({42,0,294},{82,85,65},2);
    for(int S : {-1,1}) {
        Box({42,S*86.,316},{70,2,29},3);
        Box({42+S*83.,0,316},{2,72,29},3);
    }
    Box({42,0,363},{91,94,5},2); Box({-120,0,249},{16,16,20},5);
    Box({25,0,394},{4,4,26},2); Box({25,0,420},{7,39,4},2);
    UStaticMesh::FBuildMeshDescriptionsParams P; P.bFastBuild=true; P.bAllowCpuAccess=true;
    if (!Mesh->BuildFromMeshDescriptions({&Desc},P)) return nullptr;
    // Accurate hull and wheelhouse queries, including oblique picker traces;
    // don't turn the empty air above the foredeck into a large blocking box.
    auto* Body=Mesh->GetBodySetup(); Body->CollisionTraceFlag=CTF_UseComplexAsSimple;
    Body->InvalidatePhysicsData(); Body->CreatePhysicsMeshes();
    return Mesh;
}

static void PlaceHarborBoats(UWorld* World)
{
    if (!World || !(World->IsGameWorld() || World->WorldType==EWorldType::Editor) || !World->PersistentLevel) return;
    FString Map=World->GetOutermost()->GetName();
    Map.RemoveFromStart(TEXT("/Game/Map/"));
    if (Map!=TEXT("Big_City_LVL") && (World->StreamingLevelsPrefix.IsEmpty() || Map!=World->StreamingLevelsPrefix+TEXT("Big_City_LVL"))) return;
    UStaticMesh* Mesh=nullptr; int32 Count=0;
    for(const auto& Row : HarborBerths) {
        FActorSpawnParameters S; S.Name=*FString::Printf(TEXT("HarborLaunch_%s"),Row.Dock);
        S.OverrideLevel=World->PersistentLevel;
        if (FindObject<AStaticMeshActor>(S.OverrideLevel,*S.Name.ToString())) { ++Count; continue; }
        if (!Mesh && !(Mesh=BuildHarborLaunch())) { UE_LOG(LogManualSelection,Error,TEXT("Harbor boat mesh unavailable")); return; }
        S.ObjectFlags=RF_Transient|RF_DuplicateTransient; S.SpawnCollisionHandlingOverride=ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
        const FVector Pos=FVector(Row.X,Row.Y,Row.Z)-FVector(World->OriginLocation);
        auto* Actor=World->SpawnActor<AStaticMeshActor>(AStaticMeshActor::StaticClass(),Pos,FRotator(0,Row.Yaw,0),S);
        if (!Actor) continue;
        auto* C=Actor->GetStaticMeshComponent(); C->SetMobility(EComponentMobility::Movable); C->SetStaticMesh(Mesh);
        Actor->SetActorScale3D(FVector(Row.Scale)); C->SetCollisionProfileName(TEXT("BlockAll")); C->SetMobility(EComponentMobility::Static);
        Actor->Tags.Add(TEXT("CitySampleHarborBoat")); ++Count;
    }
    UE_LOG(LogManualSelection,Display,TEXT("CitySample harbor: %d/%d fixed moored boats"),Count,int(UE_ARRAY_COUNT(HarborBerths)));
}
