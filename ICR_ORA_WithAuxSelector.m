function [N1Next,N2Next,Info] = ICR_ORA_WithAuxSelector(P1,P2,O1,O2,B,Mode)
% ICR_ORA_WithAuxSelector
% Role-consistent offspring resource allocation for CRICMOEA-A and CRICMOEA-B.
%
% Mode = 'fixed'       : auxiliary host uses ACR_ES_FixedThreshold
% Mode = 'noconstraint': auxiliary host uses ACR_ES_NoConstraint
%
% Apart from the auxiliary host definition, the information-calibrated
% update is identical to the full ICR_ORA.

    N1 = numel(O1);
    N2 = numel(O2);
    if nargin < 5 || isempty(B)
        B = N1 + N2;
    end
    if nargin < 6
        error('ICR_ORA_WithAuxSelector:MissingMode','Mode is required.');
    end
    if N1 < 1 || N2 < 1
        error('ICR_ORA_WithAuxSelector:EmptyOffspring', ...
            'Both offspring sets must be nonempty.');
    end
    if B ~= N1 + N2
        error('ICR_ORA_WithAuxSelector:BudgetMismatch', ...
            'B must equal numel(O1)+numel(O2).');
    end
    if numel(P1) ~= numel(P2)
        error('ICR_ORA_WithAuxSelector:PopulationSizeMismatch', ...
            'P1 and P2 must have the same population size.');
    end

    NP = numel(P1);

    % Strict contribution view: [P1,O1,O2]
    StrictCandidates = [P1,O1,O2];
    StrictSelected = LocalStrictSelect(StrictCandidates,NP);

    idxO1 = NP + (1:N1);
    idxO2 = NP + N1 + (1:N2);
    StrictO1 = ismember(idxO1,StrictSelected).';
    StrictO2 = ismember(idxO2,StrictSelected).';

    % Auxiliary contribution view: [P2,O1,O2]
    AuxiliaryCandidates = [P2,O1,O2];
    switch lower(Mode)
        case 'fixed'
            [~,AuxInfo] = ACR_ES_FixedThreshold(AuxiliaryCandidates,NP);
        case 'noconstraint'
            [~,AuxInfo] = ACR_ES_NoConstraint(AuxiliaryCandidates,NP);
        otherwise
            error('ICR_ORA_WithAuxSelector:UnknownMode', ...
                'Mode must be ''fixed'' or ''noconstraint''.');
    end
    AuxiliarySelected = AuxInfo.Selected(:);

    AuxO1 = ismember(idxO1,AuxiliarySelected).';
    AuxO2 = ismember(idxO2,AuxiliarySelected).';

    % Count each offspring selected by either contribution view once.
    Success1 = StrictO1 | AuxO1;
    Success2 = StrictO2 | AuxO2;
    H1 = sum(Success1);
    H2 = sum(Success2);

    [N1Next,N2Next,Update] = ICR_UpdateFromCounts(H1,N1,H2,N2);

    Info.H1 = H1;
    Info.H2 = H2;
    Info.StrictH1 = sum(StrictO1);
    Info.StrictH2 = sum(StrictO2);
    Info.AuxiliaryH1 = sum(AuxO1);
    Info.AuxiliaryH2 = sum(AuxO2);
    Info.S1 = Update.S1;
    Info.S2 = Update.S2;
    Info.P1 = Update.P1;
    Info.P2 = Update.P2;
    Info.JSInformation = Update.JSInformation;
    Info.Lambda = Update.Lambda;
    Info.Q1 = Update.Q1;
    Info.Q2 = Update.Q2;
end

function Selected = LocalStrictSelect(Population,N)
    Fitness = CalFitness(Population.objs,Population.cons);
    Next = Fitness < 1;
    if sum(Next) < N
        [~,Rank] = sort(Fitness,'ascend');
        Next(Rank(1:N)) = true;
    elseif sum(Next) > N
        Candidate = find(Next);
        Del = LocalTruncation(Population(Candidate).objs,sum(Next)-N);
        Next(Candidate(Del)) = false;
    end
    Selected = find(Next);
    Selected = Selected(:);
end

function Del = LocalTruncation(PopObj,K)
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
