function [N1Next,N2Next,Info] = ICR_ORA(P1,P2,O1,O2,B,UseAnchors,UseJS)
% ICR_ORA
% Role-consistent information-calibrated offspring resource allocation.
% The strict contribution view evaluates [P1,O1,O2].
% The auxiliary contribution view evaluates [P2,O1,O2].
% Each offspring selected by either view earns one credit for its source.
% Per-evaluation success rates determine the target allocation.
% Weighted Jensen-Shannon information controls the adjustment size.

    % Global anchors are enabled by default and disabled in CRICMOEA-F.
    if nargin < 6 || isempty(UseAnchors)
        UseAnchors = true;
    end

    % Jensen-Shannon calibration is enabled by default and disabled in CRICMOEA-G.
    if nargin < 7 || isempty(UseJS)
        UseJS = true;
    end

    N1 = numel(O1);
    N2 = numel(O2);

    if nargin < 5 || isempty(B)
        B = N1 + N2;
    end

    if N1 < 1 || N2 < 1
        error('ICR_ORA:EmptyOffspring', ...
            'Both O1 and O2 must contain at least one offspring.');
    end
    if B ~= N1 + N2
        error('ICR_ORA:BudgetMismatch', ...
            'B must equal numel(O1)+numel(O2).');
    end
    if B < 2 || B ~= round(B)
        error('ICR_ORA:InvalidBudget', ...
            'B must be an integer >= 2.');
    end

    NP1 = numel(P1);
    NP2 = numel(P2);

    if NP1 < 1 || NP2 < 1
        error('ICR_ORA:EmptyParent', ...
            'P1 and P2 must both be nonempty.');
    end
    if NP1 ~= NP2
        error('ICR_ORA:PopulationSizeMismatch', ...
            'P1 and P2 must have the same population size.');
    end

    NP = NP1;

    %% ---------------------------------------------------------------
    % 1. Strict contribution view
    %
    % Competing set:
    %   [P1,O1,O2]
    %
    % P2 parents are deliberately excluded from this probe. This prevents
    % the current weak-constraint auxiliary state from changing the
    % baseline against which new offspring are credited.
    %% ---------------------------------------------------------------
    StrictCandidates = [P1,O1,O2];
    StrictSelected = LocalStrictSelect(StrictCandidates,NP);

    StrictO1 = false(N1,1);
    StrictO2 = false(N2,1);

    idxStrictO1 = NP + (1:N1);
    idxStrictO2 = NP + N1 + (1:N2);

    StrictO1(:) = ismember(idxStrictO1,StrictSelected);
    StrictO2(:) = ismember(idxStrictO2,StrictSelected);

    %% ---------------------------------------------------------------
    % 2. Auxiliary contribution view
    %
    % Competing set:
    %   [P2,O1,O2]
    %
    % The auxiliary view uses the same selection rule as the population update.
    % It evaluates offspring from both paths against the auxiliary parents.
    %% ---------------------------------------------------------------
    AuxiliaryCandidates = [P2,O1,O2];
    [~,AuxInfo] = ACR_ES(AuxiliaryCandidates,NP,UseAnchors);
    AuxiliarySelected = AuxInfo.Selected(:);

    idxAuxO1 = NP + (1:N1);
    idxAuxO2 = NP + N1 + (1:N2);

    AuxO1 = ismember(idxAuxO1,AuxiliarySelected);
    AuxO2 = ismember(idxAuxO2,AuxiliarySelected);

    AuxO1 = AuxO1(:);
    AuxO2 = AuxO2(:);

    %% ---------------------------------------------------------------
    % 3. Complementary contribution evidence
    %
    % Success means useful to at least one role.
    % No offspring is double-counted if useful to both.
    %% ---------------------------------------------------------------
    Success1 = StrictO1 | AuxO1;
    Success2 = StrictO2 | AuxO2;

    H1 = sum(Success1);
    H2 = sum(Success2);

    %% 4. Both allocation rules use the same dual-view success counts
    [N1Next,N2Next,Update] = ...
        ICR_UpdateFromCounts(H1,N1,H2,N2,UseJS);

    %% Diagnostics
    Info.H1 = H1;
    Info.H2 = H2;

    Info.StrictH1 = sum(StrictO1);
    Info.StrictH2 = sum(StrictO2);
    Info.AuxiliaryH1 = sum(AuxO1);
    Info.AuxiliaryH2 = sum(AuxO2);

    Info.DualAcceptedH1 = sum(StrictO1 & AuxO1);
    Info.DualAcceptedH2 = sum(StrictO2 & AuxO2);

    Info.S1 = Update.S1;
    Info.S2 = Update.S2;
    Info.P1 = Update.P1;
    Info.P2 = Update.P2;
    Info.PooledSuccess = Update.PooledSuccess;
    Info.JSInformation = Update.JSInformation;
    Info.Lambda = Update.Lambda;
    Info.Q1 = Update.Q1;
    Info.Q2 = Update.Q2;
    Info.P1NextContinuous = Update.P1NextContinuous;
    Info.P2NextContinuous = Update.P2NextContinuous;

    Info.StrictSelected = StrictSelected;
    Info.AuxiliarySelected = AuxiliarySelected;
end


function Selected = LocalStrictSelect(Population,N)
% LocalStrictSelect
% Reproduce the strict constrained SPEA2 environmental-selection rule used
% by Main_task_EnvironmentalSelection, but return local indices instead of
% SOLUTION objects.

    n = numel(Population);

    if N < 1 || N > n || N ~= round(N)
        error('ICR_ORA:InvalidStrictCapacity', ...
            'Strict host capacity must be an integer in [1,n].');
    end

    Fitness = CalFitness(Population.objs,Population.cons);

    Next = Fitness < 1;

    if sum(Next) < N
        [~,Rank] = sort(Fitness,'ascend');
        Next(Rank(1:N)) = true;

    elseif sum(Next) > N
        Candidate = find(Next);
        Del = LocalTruncation( ...
            Population(Candidate).objs,sum(Next)-N);
        Next(Candidate(Del)) = false;
    end

    Selected = find(Next);
    Selected = Selected(:);

    if numel(Selected) ~= N
        error('ICR_ORA:StrictSelectionFailure', ...
            'Strict host view did not return exactly N solutions.');
    end
end


function Del = LocalTruncation(PopObj,K)
% Same SPEA2 nearest-neighbor truncation logic as the main task selector.

    Distance = pdist2(PopObj,PopObj);
    Distance(logical(eye(length(Distance)))) = inf;

    Del = false(1,size(PopObj,1));

    while sum(Del) < K
        Remain = find(~Del);
        Temp = sort(Distance(Remain,Remain),2);
        [~,Rank] = sortrows(Temp);
        Del(Remain(Rank(1))) = true;
    end
end
