function Selected = AuxiliaryConvergenceSelect(Z,Risk,N,OriginalIndex,UseAnchors)
% AuxiliaryConvergenceSelect
% Convergence-dominant auxiliary selection with sparse GLOBAL diversity
% anchors.
%
% Auxiliary selection proceeds as follows:
%   1) objective-only non-dominated sorting;
%   2) all complete better fronts are retained;
%   3) only the last accepted front is truncated.
%
% For the boundary front, let K be the number of remaining slots.
% Define
%
%   Kd = ceil(sqrt(K)).
%
% Then:
%   - Kd GLOBAL anchors are selected from the entire boundary front by
%     incremental maximin;
%   - the remaining K-Kd slots are selected purely by convergence to the
%     empirical ideal point.
%
% Therefore:
%   convergence is still the dominant pressure,
%   but a small number of representatives can preserve genuinely different
%   objective directions and prevent collapse to one point.
%
% No fixed diversity ratio, niche radius, or crowding parameter is used.
% Constraint risk is used only as a deterministic final tie-break.

    % Global anchors are enabled by default and disabled in CRICMOEA-F.
    if nargin < 5 || isempty(UseAnchors)
        UseAnchors = true;
    end

    n = size(Z,1);

    if nargin < 4 || isempty(OriginalIndex)
        OriginalIndex = (1:n)';
    else
        OriginalIndex = OriginalIndex(:);
    end

    Risk = Risk(:);

    if size(Risk,1) ~= n || numel(OriginalIndex) ~= n
        error('AuxiliaryConvergenceSelect:SizeMismatch', ...
            'Input sizes are inconsistent.');
    end
    if N < 1 || N > n || N ~= round(N)
        error('AuxiliaryConvergenceSelect:InvalidN', ...
            'N must be an integer in [1,n].');
    end
    if any(~isfinite(Z(:))) || any(~isfinite(Risk))
        error('AuxiliaryConvergenceSelect:NonFiniteInput', ...
            'Z and Risk must be finite.');
    end

    if n == N
        Selected = (1:n)';
        return;
    end

    %% 1. Objective-only Pareto hierarchy
    [FrontNo,MaxFNo] = NDSort(Z,N);

    Selected = find(FrontNo < MaxFNo);
    Boundary = find(FrontNo == MaxFNo);

    Selected = Selected(:);
    Boundary = Boundary(:);

    K = N - numel(Selected);

    if K <= 0
        Selected = Selected(1:N);
        return;
    end

    if numel(Boundary) < K
        error('AuxiliaryConvergenceSelect:InsufficientBoundary', ...
            'The boundary front contains fewer candidates than required.');
    end

    %% 2. Sparse global diversity budget
    Kd = ceil(sqrt(K));
    Kd = min(Kd,K);
    Kd = min(Kd,numel(Boundary));
    if ~UseAnchors
        Kd = 0;  % Fill all slots by convergence and break ties by risk.
    end

    %% 3. Select Kd GLOBAL anchors from the entire boundary front
    Anchors = GlobalAnchorSelection( ...
        Z,Risk,Boundary,Kd,OriginalIndex);

    %% 4. Fill the remaining slots purely by convergence
    RemainingNeed = K - numel(Anchors);

    RemainingBoundary = Boundary(~ismember(Boundary,Anchors));

    if RemainingNeed > 0
        OrderedRemaining = LocalSortByConvergence( ...
            RemainingBoundary,Z,Risk,OriginalIndex);

        if numel(OrderedRemaining) < RemainingNeed
            error('AuxiliaryConvergenceSelect:BoundaryFillFailure', ...
                'The boundary front cannot fill all remaining slots.');
        end

        Fill = OrderedRemaining(1:RemainingNeed);
    else
        Fill = zeros(0,1);
    end

    Pick = [Anchors(:);Fill(:)];
    Selected = [Selected;Pick];

    if numel(Selected) ~= N
        error('AuxiliaryConvergenceSelect:SelectionCountMismatch', ...
            'The selector did not return exactly N solutions.');
    end
    if numel(unique(Selected)) ~= N
        error('AuxiliaryConvergenceSelect:DuplicateSelection', ...
            'Duplicated indices were generated.');
    end

    Selected = Selected(:);
end


function Anchors = GlobalAnchorSelection( ...
    Z,Risk,Pool,Kd,OriginalIndex)
% Select sparse global anchors from the ENTIRE boundary front.
%
% The first anchor is the strongest-converged candidate.
% Subsequent anchors maximize the minimum objective-space distance to the
% current anchor set.
%
% This prevents the diversity mechanism from being restricted to an
% already collapsed convergence shortlist.

    Pool = Pool(:);

    if Kd <= 0 || isempty(Pool)
        Anchors = zeros(0,1);
        return;
    end

    Kd = min(Kd,numel(Pool));
    M = size(Z,2);

    %% First anchor: strongest convergence
    Ordered = LocalSortByConvergence( ...
        Pool,Z,Risk,OriginalIndex);

    first = Ordered(1);
    Anchors = first;

    Remaining = Pool(Pool ~= first);

    if Kd == 1
        return;
    end

    %% Initial minimum distance to first anchor
    if M == 0
        MinDist2 = zeros(numel(Remaining),1);
    else
        Delta = bsxfun(@minus,Z(Remaining,:),Z(first,:));
        MinDist2 = sum(Delta.^2,2)./M;
    end

    %% Incremental global maximin
    while numel(Anchors) < Kd
        MaxVal = max(MinDist2);
        Pos = find(MinDist2 == MaxVal);
        Candidate = Remaining(Pos);

        chosen = LocalTieByConvergence( ...
            Candidate,Z,Risk,OriginalIndex);

        Anchors(end+1,1) = chosen;

        chosenPos = find(Remaining == chosen,1,'first');
        Remaining(chosenPos) = [];
        MinDist2(chosenPos) = [];

        if numel(Anchors) >= Kd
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
