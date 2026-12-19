function Base = SelectAuxiliaryEliteBase(P2,Num,p,UseAnchors)
% SelectAuxiliaryEliteBase
% Select auxiliary base vectors for OperatorDE_rand_1 using:
%
%   sparse global direction representatives
%   + convergence-oriented elite solutions.
%
% The shared elite ratio p determines the auxiliary base pool size:
%
%   Nb = max(round(p*N),2).
%
% Define
%
%   Kb = ceil(sqrt(Nb)).
%
% Then:
%   - Kb global direction representatives are selected from the whole P2
%     population by maximin in empirical objective space;
%   - the remaining Nb-Kb base candidates are filled by convergence.
%
% This prevents all base vectors from collapsing into one local region
% while keeping the majority of the base pool convergence-oriented.
%
% No new user-defined parameter is introduced.

    % Global anchors are enabled by default and disabled in CRICMOEA-F.
    if nargin < 4 || isempty(UseAnchors)
        UseAnchors = true;
    end

    N = numel(P2);

    if N < 1 || Num < 1 || Num ~= round(Num)
        error('SelectAuxiliaryEliteBase:InvalidInput', ...
            'P2 must be nonempty and Num must be a positive integer.');
    end

    if nargin < 3 || isempty(p)
        p = 0.1;
    end

    if ~isscalar(p) || ~isfinite(p) || p <= 0 || p > 1
        error('SelectAuxiliaryEliteBase:InvalidP', ...
            'p must be a finite scalar in (0,1].');
    end

    %% 1. Empirical objective/risk information
    Z = RankObjectives01(P2.objs);

    PopCon = P2.cons;
    if isempty(PopCon)
        Risk = zeros(N,1);
    else
        [Risk,~,~] = ACR_CalibrateRisk(PopCon,N);
    end

    OriginalIndex = (1:N)';

    %% 2. Determine the elite pool size from p
    Nb = max(round(p*N),2);
    Nb = min(Nb,N);

    %% 3. Sparse global base anchors
    Kb = ceil(sqrt(Nb));
    Kb = min(Kb,Nb);
    if ~UseAnchors
        Kb = 0;  % Reserve no anchor slots and retain the full elite pool size.
    end

    Anchors = GlobalBaseAnchorSelection( ...
        Z,Risk,(1:N)',Kb,OriginalIndex);

    %% 4. Fill remaining base-pool slots by convergence
    RemainingNeed = Nb - numel(Anchors);

    Remaining = (1:N)';
    Remaining(ismember(Remaining,Anchors)) = [];

    if RemainingNeed > 0
        Ordered = LocalSortByConvergence( ...
            Remaining,Z,Risk,OriginalIndex);

        EliteIndex = [Anchors(:);Ordered(1:RemainingNeed)];
    else
        EliteIndex = Anchors(:);
    end

    if numel(EliteIndex) ~= Nb
        error('SelectAuxiliaryEliteBase:PoolSizeMismatch', ...
            'Elite base pool does not contain the requested number.');
    end

    %% 5. Random base sampling from the mixed elite pool
    Pick = randi(numel(EliteIndex),1,Num);
    Base = P2(EliteIndex(Pick));
end


function Anchors = GlobalBaseAnchorSelection( ...
    Z,Risk,Pool,Kb,OriginalIndex)
% Sparse global representatives for the elite base pool.

    Pool = Pool(:);

    if Kb <= 0 || isempty(Pool)
        Anchors = zeros(0,1);
        return;
    end

    Kb = min(Kb,numel(Pool));
    M = size(Z,2);

    %% First representative: strongest convergence
    Ordered = LocalSortByConvergence( ...
        Pool,Z,Risk,OriginalIndex);

    first = Ordered(1);
    Anchors = first;

    Remaining = Pool(Pool ~= first);

    if Kb == 1
        return;
    end

    %% Initial distances
    if M == 0
        MinDist2 = zeros(numel(Remaining),1);
    else
        Delta = bsxfun(@minus,Z(Remaining,:),Z(first,:));
        MinDist2 = sum(Delta.^2,2)./M;
    end

    %% Global maximin representatives
    while numel(Anchors) < Kb
        MaxVal = max(MinDist2);
        Pos = find(MinDist2 == MaxVal);
        Candidate = Remaining(Pos);

        chosen = LocalTieByConvergence( ...
            Candidate,Z,Risk,OriginalIndex);

        Anchors(end+1,1) = chosen;

        chosenPos = find(Remaining == chosen,1,'first');
        Remaining(chosenPos) = [];
        MinDist2(chosenPos) = [];

        if numel(Anchors) >= Kb
            break;
        end

        if M == 0
            d2 = zeros(numel(Remaining),1);
        else
            Delta = bsxfun(@minus,Z(Remaining,:),Z(chosen,:));
            d2 = sum(Delta.^2,2)./M;
        end

        MinDist2 = min(MinDist2,d2);
    end
end


function Ordered = LocalSortByConvergence( ...
    Candidate,Z,Risk,OriginalIndex)
% Convergence -> lower risk -> original index.

    Candidate = Candidate(:);

    if isempty(Candidate)
        Ordered = Candidate;
        return;
    end

    M = size(Z,2);

    if M == 0
        Conv = zeros(numel(Candidate),1);
    else
        Conv = sqrt(sum(Z(Candidate,:).^2,2)./M);
    end

    Key = [Conv,Risk(Candidate),OriginalIndex(Candidate)];
    [~,Order] = sortrows(Key,[1 2 3]);

    Ordered = Candidate(Order);
end


function chosen = LocalTieByConvergence( ...
    Candidate,Z,Risk,OriginalIndex)
% Maximin tie -> convergence -> risk -> index.

    Ordered = LocalSortByConvergence( ...
        Candidate,Z,Risk,OriginalIndex);

    chosen = Ordered(1);
end
