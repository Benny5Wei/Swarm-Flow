// Read-only, local to the opted-in CitySample streaming session. No movement, control, or camera calls.
FVector SiteNed(const NedTransform& T, const FVector& P)
{
    const auto N = T.toGlobalNed(P);
    return FVector(N.x(), N.y(), N.z());
}
FObject SiteBodyBounds(const FHitResult& H, const NedTransform& T)
{
    auto* C = H.GetComponent();
    if (!C || C->Mobility != EComponentMobility::Static) return nullptr;
    // In particular FastGeo::CalcBounds returns the whole cell. Its virtual
    // GetBodyInstance(index), in contrast, resolves the encoded Hit.Item.
    if (H.Item == INDEX_NONE && (!Cast<UStaticMeshComponent>(C) || Cast<UInstancedStaticMeshComponent>(C))) return nullptr;
    FBodyInstance* B = C->GetBodyInstance(NAME_None, false, H.Item);
    if (!B || B->WeldParent || !B->IsValidBodyInstance() || B->InstanceBodyIndex != H.Item) return nullptr;
    const FBox Box = B->GetBodyBounds();
    if (!Box.IsValid || !Finite(Box.Min) || !Finite(Box.Max) || !Box.ExpandBy(.05*T.fromNed(1.f)).IsInsideOrOn(H.ImpactPoint)) return nullptr;
    const FVector A = SiteNed(T,Box.Min), Z = SiteNed(T,Box.Max);
    auto R = Object(); R->SetStringField(TEXT("schema"),TEXT("selected-static-body-aabb-v1"));
    R->SetStringField(TEXT("component_path"),C->GetPathName()); R->SetNumberField(TEXT("hit_item"),H.Item);
    SetVector(R,TEXT("min_world_ned_m"),A.ComponentMin(Z)); SetVector(R,TEXT("max_world_ned_m"),A.ComponentMax(Z));
    return R;
}
void SiteOpticalParams(UWorld* W, FCollisionQueryParams& Q)
{
    if (W->GetOutermost()->GetName() != TEXT("/Game/Map/Big_City_LVL")) return;
    auto* Floor = FindObject<AStaticMeshActor>(W->PersistentLevel,TEXT("StaticMeshActor_UAID_70208409E68335F700_2069270985"));
    if (Floor && Floor->GetStaticMeshComponent() && !Floor->GetStaticMeshComponent()->IsVisible()) Q.AddIgnoredComponent(Floor->GetStaticMeshComponent());
}
FObject SiteHit(const FHitResult& H,const NedTransform& T)
{
    auto R = Object(); R->SetBoolField(TEXT("blocking_hit"),H.bBlockingHit); R->SetBoolField(TEXT("start_penetrating"),H.bStartPenetrating);
    if (H.GetComponent() && H.bBlockingHit)
    {
        R->SetStringField(TEXT("component_path"),H.GetComponent()->GetPathName()); R->SetNumberField(TEXT("hit_item"),H.Item);
        SetVector(R,TEXT("impact_world_ned_m"),SiteNed(T,H.ImpactPoint));
        R->SetBoolField(TEXT("static"),H.GetComponent()->Mobility == EComponentMobility::Static);
    }
    return R;
}
bool MeasureSiteTask(ASimModeBase* Sim, const FObject& Q, const FObject& R, const FVector& Center, double Radius)
{
    if (!Sim || !Sim->isPaused() || !Sim->getApiProvider()) return false;
    const auto& T = Sim->getGlobalNedTransform(); UWorld* W = Sim->GetWorld();
    const auto Ue = [&](const FVector& P){return T.fromGlobalNed(NedTransform::Vector3r(P.X,P.Y,P.Z));};
    FString Mode; const FObject *Ref=nullptr, *Vehicles=nullptr; const FValues* Samples=nullptr;
    FVector Start, End;
    if (!Q->TryGetStringField(TEXT("mode"),Mode) || !Q->TryGetObjectField(TEXT("vehicles"),Vehicles)) return false;
    const bool Rotation = Mode==TEXT("rotation_route");
    if (!Rotation && ((Mode!=TEXT("route") && Mode!=TEXT("views")) || !Q->TryGetObjectField(TEXT("reference_hit"),Ref) ||
        !ReadVector(*Ref,TEXT("trace_start_world_ned_m"),Start) || !ReadVector(*Ref,TEXT("trace_end_world_ned_m"),End) ||
        !Q->TryGetArrayField(TEXT("surface_points"),Samples) || Samples->Num()!=9)) return false;
    auto Names = Sim->getApiProvider()->getVehicleSimApis().keys();
    // Match WorldSimApi::listVehicles: "" aliases the default pawn, it is not a vehicle.
    Names.erase(std::remove(Names.begin(),Names.end(),std::string()),Names.end());
    if (Names.size()<3 || Names.size()>10 || int32(Names.size())!=(*Vehicles)->Values.Num()) return false;
    TArray<AActor*> Fleet; TMap<FString,APawn*> ByName;
    for (const auto& N : Names)
    {
        const FString Name(UTF8_TO_TCHAR(N.c_str())); APawn* Found=nullptr;
        for (TActorIterator<APawn> It(W); It; ++It) if (It->GetName()==Name) { if (Found) return false; Found=*It; }
        if (!Found) return false;
        ByName.Add(Name,Found); Fleet.Add(Found);
    }
    if (!Rotation)
    {
        FCollisionQueryParams AnchorQuery(SCENE_QUERY_STAT(SiteReference),true); AnchorQuery.AddIgnoredActors(Fleet); SiteOpticalParams(W,AnchorQuery);
        FHitResult H(ForceInit); W->LineTraceSingleByChannel(H,Ue(Start),Ue(End),ECC_Visibility,AnchorQuery);
        R->SetObjectField(TEXT("observed"),SiteHit(H,T));
        if (auto B = SiteBodyBounds(H,T)) R->SetObjectField(TEXT("instance_bounds"),B);
    }
    auto Results=Object(); R->SetObjectField(TEXT("vehicles"),Results);
    for (const auto& N : Names)
    {
        const FString Name(UTF8_TO_TCHAR(N.c_str())); const FObject* V=nullptr;
        if (!(*Vehicles)->TryGetObjectField(Name,V)) return false;
        APawn* Pawn=ByName.FindChecked(Name); const FVector Actual=SiteNed(T,Pawn->GetActorLocation());
        auto Row=Object(); Results->SetObjectField(Name,Row); SetVector(Row,TEXT("actor_world_ned_m"),Actual);
        if (Mode==TEXT("route") || Rotation)
        {
            const auto* Body=Cast<UPrimitiveComponent>(Pawn->GetRootComponent()); if (!Body) return false;
            const FValues* Goals=nullptr; if (!(*V)->TryGetArrayField(TEXT("goals"),Goals) || Goals->IsEmpty() || Goals->Num()>(Rotation?9:2)) return false;
            FVector From=Actual; FValues Legs; double Total=0.;
            for (const auto& Value : *Goals)
            {
                FVector To; if (!Value.IsValid() || Value->Type!=EJson::Object || !ReadVector(Value->AsObject(),TEXT("p"),To)) return false;
                const double Length=FVector::Dist(From,To); Total+=Length;
                if (Total>100.25 || FVector::Dist(To,Center)>Radius || FVector::Dist(From,Center)>Radius) return false;
                const int32 Steps=FMath::Max(1,FMath::CeilToInt(Length/10.)); auto Leg=Object(); FValues Segments;
                SetVector(Leg,TEXT("from"),From); SetVector(Leg,TEXT("to"),To);
                for (int32 I=0; I<Steps; ++I)
                {
                    const FVector A=Ue(FMath::Lerp(From,To,double(I)/Steps)), B=Ue(FMath::Lerp(From,To,double(I+1)/Steps));
                    FValues Hits;
                    for (bool Complex : {false,true})
                    {
                        FCollisionQueryParams P(SCENE_QUERY_STAT(SiteCorridor),Complex); P.AddIgnoredActors(Fleet); P.bFindInitialOverlaps=true;
                        FHitResult Block(ForceInit); W->SweepSingleByChannel(Block,A,B,FQuat::Identity,Body->GetCollisionObjectType(),FCollisionShape::MakeSphere(T.fromNed(1.f)),P);
                        Hits.Add(MakeShared<FJsonValueObject>(SiteHit(Block,T)));
                    }
                    Segments.Add(MakeShared<FJsonValueArray>(Hits));
                }
                Leg->SetArrayField(TEXT("segments"),Segments); Legs.Add(MakeShared<FJsonValueObject>(Leg)); From=To;
            }
            Row->SetArrayField(TEXT("legs"),Legs);
        }
        else
        {
            FVector Camera; if (!ReadVector(*V,TEXT("camera"),Camera) || FVector::Dist(Camera,Actual)>2.) return false;
            SetVector(Row,TEXT("camera"),Camera); FValues Rays;
            for (const auto& Value : *Samples)
            {
                FVector P; if (!Value.IsValid() || Value->Type!=EJson::Object || !ReadVector(Value->AsObject(),TEXT("p"),P) || FVector::Dist(P,Center)>Radius) return false;
                const FVector Extended=P+(P-Camera).GetSafeNormal()*.15; FValues Hits;
                for (bool Complex : {false,true})
                {
                    FCollisionQueryParams Opt(SCENE_QUERY_STAT(SiteVisibility),Complex); SiteOpticalParams(W,Opt);
                    if (!Complex) Opt.AddIgnoredActor(Pawn); // Own rendered body and all peers still occlude the exact mesh trace.
                    FHitResult Seen(ForceInit); W->LineTraceSingleByChannel(Seen,Ue(Camera),Ue(Extended),ECC_Visibility,Opt);
                    Hits.Add(MakeShared<FJsonValueObject>(SiteHit(Seen,T)));
                }
                auto Ray=Object(); SetVector(Ray,TEXT("p"),P); Ray->SetArrayField(TEXT("hits"),Hits); Rays.Add(MakeShared<FJsonValueObject>(Ray));
            }
            Row->SetArrayField(TEXT("rays"),Rays);
        }
    }
    return true;
}
