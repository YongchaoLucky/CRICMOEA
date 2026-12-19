function [N1Next,N2Next,Info] = DirectSuccessORA(P1,P2,O1,O2,B)
% DirectSuccessORA
% Ablation E: dynamic resource allocation without role-consistent
% information calibration/complementary cross-role evidence.
%
% Source 1 is evaluated only by its direct strict-host survival in [P1,O1].
% Source 2 is evaluated only by its direct auxiliary-host survival in
% [P2,O2]. The next budget is allocated directly in proportion to the two
% empirical success rates. No Jensen-Shannon information calibration and
% no cross-role union credit are used.

    N1 = numel(O1);
    N2 = numel(O2);
    if nargin < 5 || isempty(B)
        B = N1 + N2;
    end
    if N1 < 1 || N2 < 1 || B ~= N1 + N2
        error('DirectSuccessORA:InvalidBudget', ...
            'Require nonempty O1/O2 and B = numel(O1)+numel(O2).');
    end

    NP = numel(P1);
    if NP ~= numel(P2)
        error('DirectSuccessORA:PopulationSizeMismatch', ...
            'P1 and P2 must have the same size.');
    end

    % Direct strict-host success of source 1
    StrictCandidates = [P1,O1];
    StrictSelected = LocalStrictSelect(StrictCandidates,NP);
    idxO1 = NP + (1:N1);
    H1 = sum(ismember(idxO1,StrictSelected));

    % Direct auxiliary-host success of source 2
    AuxiliaryCandidates = [P2,O2];
    [~,AuxInfo] = ACR_ES(AuxiliaryCandidates,NP);
    AuxSelected = AuxInfo.Selected(:);
    idxO2 = NP + (1:N2);
    H2 = sum(ismember(idxO2,AuxSelected));

    S1 = H1/N1;
    S2 = H2/N2;
    P1cur = N1/B;

    if S1 + S2 > 0
        Q1 = S1/(S1+S2);
    else
        Q1 = P1cur;
    end

    N1Next = round(B*Q1);
    N1Next = min(max(N1Next,1),B-1);
    N2Next = B - N1Next;

    Info.H1 = H1;
    Info.H2 = H2;
    Info.S1 = S1;
    Info.S2 = S2;
    Info.Q1 = Q1;
    Info.Q2 = 1-Q1;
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
