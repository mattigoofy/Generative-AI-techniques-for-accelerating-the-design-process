%% geartrain_from_sequence.m
% Builds a Simscape Driveline model from a GearFormer sequence + JSON catalogue
clc; clear;


%% --- Input ---
fid  = fopen("./output/pipeline/4-simulation_results.json");
raw  = fread(fid, inf);
str  = char(raw');
fclose(fid);
inputs = jsondecode(str);

VISUAL = false;

CATALOGUE_PATH = './utils/catalogue.json';
input_torque   = 1;       % Nm
damper_load    = 1e-6;   % Nm/(rad/s)
sim_time       = '10';

%% --- Load catalogue ---
fid  = fopen(CATALOGUE_PATH);
raw  = fread(fid, inf);
str  = char(raw');
fclose(fid);
catalogue = jsondecode(str);

%% --- Load libraries ---
load_system('sdl_lib');
load_system('fl_lib');
load_system('nesl_utility');


%% --- Walk sequence and build model ---

results = inputs;

for input_nr = 1:length(inputs)
    sequence = inputs(input_nr).gear_train_sequence;
    bdclose('all');

    %% --- Create model ---
    mdl = 'gt_sequence';
    if bdIsLoaded(mdl), close_system(mdl, 0); end
    new_system(mdl);
    if VISUAL
        open_system(mdl);
    else
        load_system(mdl)
    end


    col        = 1;   % current column position for block layout
    shaft_col  = 1;   % tracks shaft segments

    % State
    last_gear_tok    = '';
    last_gear_col    = 0;
    last_node        = '';  % last connected physical port in chain
    gear_stage_count = 0;
    inertia_count    = 0;
    gear_count       = 0;
    sensor_count     = 0;

    % Track blocks for connection
    blocks = {};  % cell array of structs with .name, .type, .col
    gear_type = {};

    %--- Add input torque source ---
    add_block('simulink/Sources/Constant', ...
        [mdl '/Input_Torque'], 'Value', num2str(input_torque), 'Position', blkpos(1,1));
    add_block('nesl_utility/Simulink-PS Converter', ...
        [mdl '/Torque_Conv'], 'Position', blkpos(2,1));
    add_block('fl_lib/Mechanical/Mechanical Sources/Ideal Torque Source', ...
        [mdl '/Input_Source'], 'Orientation', 'left', 'Position', blkpos(3,1));
    add_block('fl_lib/Mechanical/Rotational Elements/Mechanical Rotational Reference', ...
        [mdl '/Ref_Input'], 'Position', blkpos(2,2));
    add_block('nesl_utility/Solver Configuration', ...
        [mdl '/SolverConfig'], 'Position', blkpos(4,0));

    add_line(mdl, 'Input_Torque/1',     'Torque_Conv/1');
    add_line(mdl, 'Torque_Conv/RConn1', 'Input_Source/RConn1');
    add_line(mdl, 'Ref_Input/LConn1',   'Input_Source/RConn2');

    % Chain starts at Input_Source output
    chain_col  = 5;
    prev_port  = 'Input_Source/LConn1';
    prev_gear_tok = '';

    n = length(sequence);
    for i=1:n
        tok = sequence{i};

        %% --- GEAR ---
        if contains(tok,'MSGA') || contains(tok,'SBSG') || ...
        contains(tok,'MMSG') || contains(tok,'AG')   || ...
        contains(tok,'SWG')  || (contains(tok,'MHP') && contains(tok,'R'))
            entry = get_cat(catalogue, tok);
            J     = compute_inertia(catalogue, tok);

            % Add inertia for this gear
            inertia_count = inertia_count + 1;
            iname = sprintf('Inertia_%d', inertia_count);
            add_block('fl_lib/Mechanical/Rotational Elements/Inertia', ...
                [mdl '/' iname], ...
                'inertia', num2str(J), ...
                'num_ports', '2', ...
                'Orientation', 'right', ...
                'Position', blkpos(chain_col, 1));

            % Add torque sensor inline before inertia
            sensor_count = sensor_count + 1;
            tsname = sprintf('T_Sensor_%d', sensor_count);
            add_block('fl_lib/Mechanical/Mechanical Sensors/Ideal Torque Sensor', ...
                [mdl '/' tsname], 'Position', blkpos(chain_col-1, 1));

            % Add motion sensor branching off
            wsname = sprintf('W_Sensor_%d', sensor_count);
            add_block('fl_lib/Mechanical/Mechanical Sensors/Ideal Rotational Motion Sensor', ...
                [mdl '/' wsname], 'Position', blkpos(chain_col, 2));
            refname = sprintf('Ref_W_%d', sensor_count);
            add_block('fl_lib/Mechanical/Rotational Elements/Mechanical Rotational Reference', ...
                [mdl '/' refname], 'Position', blkpos(chain_col+1, 2));

            % PS converters and workspace loggers
            psc_t = sprintf('PSC_T_%d', sensor_count);
            psc_w = sprintf('PSC_W_%d', sensor_count);
            log_t = sprintf('Log_T_%d', sensor_count);
            log_w = sprintf('Log_W_%d', sensor_count);
            add_block('nesl_utility/PS-Simulink Converter', ...
                [mdl '/' psc_t], 'Orientation', 'down', 'Position', blkpos(chain_col-1,3));
            add_block('nesl_utility/PS-Simulink Converter', ...
                [mdl '/' psc_w], 'Orientation', 'down', 'Position', blkpos(chain_col,3));
            add_block('simulink/Sinks/To Workspace', [mdl '/' log_t], ...
                'VariableName', sprintf('T_%d', sensor_count), ...
                'SaveFormat', 'timeseries', 'Orientation', 'down', 'Position', blkpos(chain_col-1,4));
            add_block('simulink/Sinks/To Workspace', [mdl '/' log_w], ...
                'VariableName', sprintf('W_%d', sensor_count), ...
                'SaveFormat', 'timeseries', 'Orientation', 'down', 'Position', blkpos(chain_col,4));

            % Connect torque sensor inline
            add_line(mdl, prev_port,               [tsname '/LConn1']);
            add_line(mdl, [tsname '/RConn1'],       [iname  '/LConn1']);

            % Connect motion sensor branch
            add_line(mdl, [iname '/LConn1'],        [wsname '/LConn1']);
            add_line(mdl, [refname '/LConn1'],      [wsname '/RConn1']);

            % Connect sensor outputs to workspace
            add_line(mdl, [tsname '/RConn2'],       [psc_t '/LConn1']);
            add_line(mdl, [wsname '/RConn2'],       [psc_w '/LConn1']);
            add_line(mdl, [psc_t '/1'],             [log_t '/1']);
            add_line(mdl, [psc_w '/1'],             [log_w '/1']);

            % Solver on first inertia
            if inertia_count == 1
                add_line(mdl, [iname '/LConn1'], 'SolverConfig/RConn1');
            end

            prev_port     = [iname '/RConn1'];
            prev_gear_tok = tok;
            chain_col     = chain_col + 2;

        %% --- SHAFT ---
        elseif startsWith(tok, 'SH-') || contains(tok,'MRGF') || ...
            (contains(tok,'MHP') && contains(tok,'L'))
            % Shafts are physical — in Driveline they're just the
            % connection wire. No block needed, pass through.
            % (shaft inertia already captured by adjacent gear inertias)

        %% --- MESH ---
        elseif contains(tok, 'mesh')
            % Mesh = gear pair connection
            % prev_gear_tok is driver, next gear token is follower
            % Find next gear token
            next_gear_tok = '';
            for j = i+1:n
                ntok = sequence{j};
                if contains(ntok,'MSGA') || contains(ntok,'SBSG') || ...
                contains(ntok,'MMSG') || contains(ntok,'AG')   || ...
                contains(ntok,'SWG')
                    next_gear_tok = ntok;
                    break;
                end
            end

            if ~isempty(prev_gear_tok) && ~isempty(next_gear_tok)
                ratio = gear_ratio(catalogue, prev_gear_tok, next_gear_tok);

                % Determine gear block type
                gear_count = gear_count + 1;
                gname = sprintf('Gear_%d', gear_count);
                gear_type{sensor_count}    = sprintf('%s x %s', prev_gear_tok, next_gear_tok);

                if contains(prev_gear_tok,'SWG') || contains(next_gear_tok,'SWG') || ...
                contains(prev_gear_tok,'AG')  || contains(next_gear_tok,'AG')
                    if ratio < 1        % make sure the ration is always >1 for worm gears
                        ratio = 1/ratio; 
                    end
                    
                    if contains(prev_gear_tok,'AG') || contains(prev_gear_tok,'SWG')
                        % prev is worm shaft (W port = input)
                        in_port  = [gname '/RConn1'];  % W
                        out_port = [gname '/LConn1'];  % G
                        orientation = "left";
                    else
                        % next is worm shaft, so ports are flipped
                        in_port  = [gname '/LConn1'];  % G becomes input
                        out_port = [gname '/RConn1'];  % W becomes output
                        orientation = "right";
                    end

                    % Worm gear
                    add_block('sdl_lib/Gears/Worm Gear', [mdl '/' gname], ...
                        'ratio', num2str(ratio), ...
                        'thread_type', 'sdl.enum.handedness.right', ...
                        'orientation', orientation, 'Position', blkpos(chain_col-1, 1));
                else
                    % Simple gear (bevel, spur, miter all use Simple Gear in Driveline)
                    add_block('sdl_lib/Gears/Simple Gear', [mdl '/' gname], ...
                        'ratio', num2str(ratio), ...
                        'Position', blkpos(chain_col-1, 1));

                    in_port  = [gname '/LConn1'];
                    out_port = [gname '/RConn1'];
                end

                add_line(mdl, prev_port, in_port)
                prev_port = out_port;
                chain_col = chain_col + 1;
            end

        %% --- TRANSLATE ---
        elseif contains(tok, 'translate')
            % Axis direction change — no Driveline block needed
            % Driveline is 1D, axis changes are abstracted away

        end

        i = i + 1;
    end

    %% --- Add output load and terminate chain ---
    add_block('fl_lib/Mechanical/Rotational Elements/Rotational Damper', ...
        [mdl '/Output_Load'], 'D', num2str(damper_load), ...
        'Position', blkpos(chain_col-1, 1));
    add_block('fl_lib/Mechanical/Rotational Elements/Mechanical Rotational Reference', ...
        [mdl '/Ref_Load'], 'Position', blkpos(chain_col, 2));

    add_line(mdl, prev_port,               'Output_Load/LConn1');
    add_line(mdl, 'Output_Load/RConn1',    'Ref_Load/LConn1');

    %% --- Save and simulate ---
    % save_system(mdl, [mdl '.slx']);  % in case you want to save it to a local file
    simOut = sim(mdl, 'StopTime', sim_time);

    %% --- Post-process all logged signals ---
    fprintf('\n========= GEARTRAIN SIMULATION RESULTS =========\n');
    fprintf('Blocks simulated: %d gear stages, %d inertias\n', gear_count, inertia_count);
    fprintf('\n--- Per-shaft power and torque at steady state ---\n');

    % results(input_nr).matlab_sim = struct();

    all_T = {}; all_W = {};
    for k = 1:sensor_count
        T = simOut.(sprintf('T_%d', k)).Data;
        W = simOut.(sprintf('W_%d', k)).Data;
        all_T{k} = T;
        all_W{k} = W;

        valid = abs(T .* W) > 1e-6;
        if any(valid)
            T_ss = mean(T(valid));
            W_ss = mean(W(valid));
            P_ss = T_ss * W_ss;
            fprintf('Stage %2d | T = %8.4f Nm | W = %8.4f rad/s | P = %8.4f W\n', ...
                k, T_ss, W_ss, P_ss);
            
            if k == 1
                stage_name = "input";
            else
                if isempty(gear_type{k-1})      % sensor evaluates previous gears
                    stage_name = "shaft";
                else
                    stage_name = gear_type{k-1};
                end
            end
            results(input_nr).matlab_sim.(sprintf("stage_%d", k)) = struct( ...
                                                                        'torque',       T_ss,       ...
                                                                        'speed',        W_ss,       ...
                                                                        'power',        P_ss,       ...
                                                                        'stage_name',   stage_name  ...
                                                                    );
        end
    end

    % Efficiency between consecutive stages
    fprintf('\n--- Efficiency per stage ---\n');
    for k = 1:sensor_count-1
        T1 = all_T{k};   W1 = all_W{k};
        T2 = all_T{k+1}; W2 = all_W{k+1};
        P1 = T1 .* W1;   P2 = T2 .* W2;
        valid = abs(P1) > 1e-6;
        if any(valid)
            eff = mean(abs(P2(valid) ./ P1(valid))) * 100;
            fprintf('Stage %d -> %d:\t %.2f%%\n', k, k+1, eff);
            % if isempty(gear_type{k})
            %     fprintf('Stage %d -> %d [%s]:\t\t %.2f%%\n', k, k+1, "shaft only", eff);
            % else
            %     fprintf('Stage %d -> %d [%s]:\t %.2f%%\n', k, k+1, gear_type{k}, eff);
            % end
        end
    end

    fprintf('=================================================\n');
end

%% --- Write merged results back to designs.json ---
% Ensure results is always an array, even with a single element
if isstruct(results)
    if numel(results) == 1
        results_cell = {results};  % Wrap single struct in a cell
    else
        results_cell = num2cell(results);  % Convert struct array to cell array
    end
else
    results_cell = results;
end

out_str = jsonencode(results_cell, 'PrettyPrint', true);
fid = fopen('./output/pipeline/4-matlab_simulation_results.json', 'w');
fprintf(fid, '%s', out_str);
fclose(fid);
fprintf('Results written to 4-matlab_simulation_results.json\n');

%% cleanup
if ~VISUAL
  close_system(mdl, 0);
end

%% --- Position helper ---
function pos = blkpos(col, row)
    pos = [50+(col-1)*160, 100+(row-1)*130, ...
           50+(col-1)*160+80, 100+(row-1)*130+60];
end

%% --- Helper: get catalogue entry ---
function entry = get_cat(catalogue, tok)
    % MATLAB jsondecode replaces - and . with _ in field names
    key = strrep(tok, '-', '_');
    key = strrep(key, '.', '_');
    if isfield(catalogue, key)
        entry = catalogue.(key);
    else
        entry = struct();
    end
end

%% --- Helper: compute gear ratio from two tokens ---
function r = gear_ratio(catalogue, driver_tok, follower_tok)
    d = get_cat(catalogue, driver_tok);
    f = get_cat(catalogue, follower_tok);
    if isfield(d, 'no_of_teeth') && isfield(f, 'no_of_teeth')
        r = f.no_of_teeth / d.no_of_teeth;
    elseif isfield(d, 'pitch_dia') && isfield(f, 'pitch_dia')
        r = f.pitch_dia / d.pitch_dia;
    else
        r = 1.0;
        warning('Could not compute ratio for %s -> %s, defaulting to 1', driver_tok, follower_tok);
    end
end

%% --- Helper: compute inertia from catalogue (solid cylinder) ---
function J = compute_inertia(catalogue, tok)
    entry = get_cat(catalogue, tok);
    if isfield(entry, 'weight') && isfield(entry, 'outside_dia')
        J = 0.5 * entry.weight * (entry.outside_dia/2)^2;
    elseif isfield(entry, 'weight') && isfield(entry, 'pitch_dia')
        J = 0.5 * entry.weight * (entry.pitch_dia/2)^2;
    else
        J = 1e-4;
    end
end


